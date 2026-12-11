# PAOD forwarder and slack block

The part of PAOD on the request path: a thin reverse proxy in front of an OpenAI-compatible engine
(vLLM, SGLang) that tracks, per in-flight request, how much more delay the request can absorb, and
publishes one conservative "the service can be held for X ms right now" value in shared memory. The
arbiter (`core/arbiter.c`) reads it to size windows; the node daemon (`core/paodd.py`) starts one
forwarder per service.

## Files

| file | what |
|---|---|
| `forwarder.py` | the proxy (aiohttp + uvloop), request accounting, publication, JSONL logs |
| `tracker.py` | slack model and rolling estimates; pure logic, also used by offline replay |
| `slackshm.py` | block layout, Python writer and reader |
| `core/paod_slack.h` | the same layout for C readers/writers, with a seqlock read helper |
| `shmread.py`, `shmread.c` | print a block (Python; C as a layout cross-check) |
| `validate/` | correctness, load rows, agreement, offline check, torn-read stress reader |

Run: `python forwarder.py --listen 127.0.0.1:8262 --upstream 127.0.0.1:8261 --tier interactive
--extra-tier server --shm /dev/shm/paod-slack.8261 --log-dir DIR`, then point clients at 8262.
`python shmread.py /dev/shm/paod-slack.8261 --watch 0.5` prints the block. `--upstream-from ADDR` makes the
connections to the engine come from a fixed local address (the daemon's port redirect leaves 127.0.0.2 alone).

## Proxy behaviour

- Every method and path is forwarded to the upstream with the raw path and query, the request body
  and all headers except hop-by-hop ones (`Connection`, `Keep-Alive`, `Transfer-Encoding`, `TE`,
  `Trailer`, `Upgrade`, `Proxy-*`); `Host` is passed unchanged. Status, reason, response headers
  (minus hop-by-hop) and body bytes are passed back unchanged; no decompression (`auto_decompress=False`).
  Header names may be re-cased (HTTP header names are case-insensitive).
- Responses are streamed: each read from the upstream socket is written to the client before it is
  parsed. Nothing is buffered except the body of a tracked non-streaming response, which is copied
  aside (after forwarding) to read its `usage`.
- Client disconnect: aiohttp handler cancellation; the upstream connection is closed at once, which
  vLLM treats as an abort. Works before the first token and mid-stream (validated).
- Upstream connections are pooled with a 2 s idle lifetime, shorter than vLLM's 5 s keep-alive, so a
  request is never sent on a connection the engine is closing.

## Accounting

Tracked: `POST /v1/completions` and `/v1/chat/completions`. Per request: arrival (when the request
body has been read), first-token time, token count, last-token time, `max_tokens`
(`max_completion_tokens` first for chat), stream flag, `n`.

- Streaming: a chunk with choices is one engine step for that request. Without logprobs a chunk is
  counted as one token. That is exact for vLLM without speculative decoding; if a chunk carries
  several tokens (speculative decoding, vLLM output coalescing under API-server lag, `--stream-interval`)
  the count is low, which makes the TPOT budget smaller, i.e. the hold more conservative. If the
  chunk has logprobs, their token list length is used. Chat: the first chunk that only announces the
  role (`delta.role`, empty content) is not a token. A `usage` block (when the client asked for
  `stream_options.include_usage`) gives the exact count at the end; the logged TPOT uses it.
  `n > 1`: tokens are counted per choice index and the request's count is the minimum over choices.
  Logged per request: `n` (counted), `n_usage`, `n_multi` (chunks that carried > 1 token per logprobs).
- Non-streaming: only arrival and completion are visible. The slack treats the limits as an
  end-to-end budget `L_ttft + L_tpot * (max_tokens - 1)` and projects the finish time from the
  rolling estimates. This is an estimate, not a bound.

## Slack model

A hold of X starting now delays every not-yet-emitted token of every in-flight request by X (the
engine stops between two steps). Two rolling estimates (from the forwarder's own observations):

- `ttft_res`: q-quantile (default p99) of TTFT over the last `--window` s (at least the last 20
  samples); before 5 samples exist the tracker is *cold* and publishes hold 0.
- `g`: q-quantile (default p90) of inter-chunk gaps over the last 2 s (at least 20 samples): the
  time one more step takes.
- Prompt-length fit (default; `--no-lenfit` turns it off): TTFT correlates strongly with prompt
  length (r = 0.91 on the validation run), and a single TTFT quantile is wrong for exactly the long
  prompts. Every 100 ms a least-squares line `TTFT ~ a + b*plen` is fitted over the same window
  (plen = prompt characters, available from the request body; at least 10 samples). Then:
  - a waiting request's reserve is `a + b*plen_i + q`, where q is the q-quantile of the residuals;
  - a request that has not arrived yet gets `max(p_q TTFT, a + b*max recent plen + q)`;
  - decoding requests see step gap `g + b * sum(plen of waiting requests)`, because those prefills
    stretch the coming steps.

Per request (seconds; L = declared limits):

- waiting (no token yet): `X = t_arr + L_ttft - now - max(ttft_res - age, g)`
- decoding with n tokens: next token expected at `t_next = max(now, t_last + g)`. If the request ends
  after N tokens its TPOT stays within the limit iff
  `X <= t_first + L_tpot*(N-1) - t_next - (N-n-1)*g`. N is not known (EOS can come at any step), so
  the published `hold` takes the minimum over N in [n+1, max_tokens] (linear in N: one of the two
  ends); `hold_maxtok` assumes N = max_tokens (right only when requests run to max_tokens).
- a request arriving during the hold waits for its end: `X <= L_ttft - max(ttft_res, g)`
  (`arrival_headroom`).
- requests already past their TTFT limit without a first token are *lost*: counted, excluded.

`hold = clamp(min(all of the above), 0, --max-hold)` (default cap 1 s).

### What `hold_us` guarantees (the contract the arbiter relies on)

- **Starting point and length.** It is computed at `publish_mono_ns`. If the engine produces no
  token during `[publish_mono_ns, publish_mono_ns + hold_us]` and then runs at normal speed again,
  no request ends over its declared per-request limits (TTFT <= `limit_ttft_us`, TPOT <=
  `limit_tpot_us`). That covers requests in flight at `publish_mono_ns` and requests that arrive
  inside the interval.
- **Decay.** Between publishes a reader **must** use `hold_us - (now - publish_mono_ns)`, clamped at 0.
  Every term shrinks at most 1:1 with time, and some stay flat for a while, so subtracting is
  conservative. The forwarder republishes every 5 ms and on every arrival, first token and
  completion. A `publish_mono_ns` older than about 50 ms means the forwarder is stalled or gone:
  treat the hold as 0.
- **Requests that arrive during the hold.** They are assumed to wait for the hold to end and then
  need up to `max(p99 TTFT, reserve(longest prompt seen in the window))` to reach their first token
  (this includes queueing at the current load). Hence `arrival_headroom = L_ttft - max(that, g)`.
  A prompt longer than any recent one can still break it.
- **Margins already included.** (a) TTFT reserve: a waiting request is assumed to need
  `max(reserve_i - age, g)` more time to its first token, where reserve_i is the prompt-length
  prediction plus the p99 residual (`ttft_res` = p99 TTFT before the fit has 10 samples). (b) `g`:
  rolling p90 of inter-chunk gaps as the duration of one more step, plus the predicted prefill time
  of the requests still waiting. (c) "The next token may be the last": the TPOT budget is taken
  at N = n+1 (or at max_tokens if that is smaller), so EOS timing cannot break it. (d) Token
  undercounting (bundled chunks) only shrinks the budget.
- **Not included.** (1) It is conditional on (a) and (b): a request whose remaining prefill or
  queueing exceeds the p99, or a step longer than the p90 gap, can still go over (the offline check
  measures how often). (2) The reader's own reaction time, and the time to reach a step boundary.
  The step that is already running when the hold starts emits its tokens on time, so it costs no
  slack; the hold window is measured from `publish_mono_ns`, so a gate that parks later must still
  release by `publish_mono_ns + hold_us`. (3) Backlog: a hold leaves queued work behind, and
  requests that arrive after the hold ends see it. (4) Non-streaming requests: estimated (see above).
- `hold_us = 0` while the tracker is cold (fewer than 5 TTFT samples) and whenever any streaming
  request's slack is negative. Requests already past their TTFT limit (`n_lost`) are excluded.

Rolling percentiles (published): p50/p99 of TTFT (requests whose first token came in the last
`--window` s) and of TPOT (requests completed in the window), the same definitions as the load
generator. Limits are configuration: `--tier interactive` (TTFT 0.5 s, TPOT 30 ms; default) or
`server` (2 s, 100 ms) or `custom`; `--extra-tier` tracks more tiers at once, each in its own block
`<shm>.<tier>`.

## Shared-memory block (layout v1.0)

File `/dev/shm/paod-slack.<engine port>`, 512 bytes, little-endian, packed. Three sections, each with
exactly one writer and its own seqlock: the writer stores `seq+1` (odd), the fields, then `seq+2`
(even); a reader copies the section and retries while `seq` was odd or changed (`paod_read()` in
`paod_slack.h`). `seq` must be stored and loaded as one aligned 8-byte access. In Python that rules
out `struct.pack_into`: it memsets the field and then writes it byte by byte, and a reader caught
seq == 0 mid-update (684 bad snapshots in 3.7e9 reads before the fix, 0 after;
`validate/shmstress.c`). `slackshm.py` uses `memoryview(mm).cast("Q")`. The Python writer relies on x86-64 store ordering (TSO); writers on weakly
ordered CPUs must use release stores/fences. `*_mono_ns` = CLOCK_MONOTONIC (same clock as Python
`time.monotonic`), `*_real_ns` = CLOCK_REALTIME. Whoever opens the file first creates it; a writer
reinitialises it only when size, magic or major version do not match.

Header, offset 0 (written once by the creator)

| off | type | field | meaning |
|---|---|---|---|
| 0 | u32 | magic | 0x4C534F49 ("IOSL") |
| 4 | u16 | ver_major | 1; readers refuse other majors |
| 6 | u16 | ver_minor | 0; additions only |
| 8 | u32 | size | 512 |
| 12 | u32 | creator_pid | |
| 16 | u64 | created_real_ns | |
| 24 | u64 | reserved | |

Forwarder section, offset 64 (writer: forwarder)

| off | type | field | unit / meaning |
|---|---|---|---|
| +0 | u64 | seq | seqlock |
| +8 | u64 | publish_mono_ns | when the values below were computed |
| +16 | u64 | publish_real_ns | same instant, wall clock |
| +24 | i64 | hold_us | us; conservative service hold (next token may be the last), >= 0 |
| +32 | i64 | hold_maxtok_us | us; same assuming every request runs to max_tokens |
| +40 | i64 | arrival_headroom_us | us; bound from requests that would arrive during the hold (may be < 0) |
| +48 | u32 | n_inflight | tracked requests in flight |
| +52 | u32 | n_waiting | streaming, no token yet |
| +56 | u32 | n_decoding | streaming, >= 1 token |
| +60 | u32 | n_nonstream | |
| +64 | u32 | n_lost | in flight, already past the TTFT limit, excluded from the hold |
| +68 | u32 | bind_kind | what set the hold: 0 none, 1 ttft, 2 tpot, 3 arrival, 4 nonstream, 5 cap, 6 cold |
| +72 | u64 | bind_req_id | forwarder request id that set it (0 if none) |
| +80 | u32 | ttft_p50_us | rolling window |
| +84 | u32 | ttft_p99_us | |
| +88 | u32 | tpot_p50_us | |
| +92 | u32 | tpot_p99_us | |
| +96 | u32 | window_s | rolling window length, s |
| +100 | u32 | n_ttft_samples | samples behind the TTFT percentiles |
| +104 | u32 | n_tpot_samples | |
| +108 | u32 | gap_q_us | step-gap estimate `g` |
| +112 | u32 | limit_ttft_us | declared limits |
| +116 | u32 | limit_tpot_us | |
| +120 | u64 | total_requests | since forwarder start |
| +128 | u64 | total_tokens | counted tokens since start |
| +136 | u64 | updates | publications since start |
| +144 | u32 | ttft_res_us | TTFT reserve in use (0 = cold) |
| +148 | u32 | max_hold_us | cap |
| +152 | u32 | writer_pid | forwarder pid |
| +156 | u32 | tier | 0 interactive, 1 server, 2 custom |

Engine section, offset 256 (writer: engine-side preload library; reserved, not written yet)

| off | type | field | meaning |
|---|---|---|---|
| +0 | u64 | seq | seqlock |
| +8 | u64 | step_counter | engine steps seen |
| +16 | u64 | last_step_boundary_mono_ns | end of the last step |
| +24 | u64 | step_dur_ewma_ns | average step duration |
| +32 | u64 | step_dur_last_ns | last step duration |
| +40 | u64 | grant_seq | set to the gate's `req_seq` once the engine is parked at a boundary |
| +48 | u64 | grant_mono_ns | when it parked |
| +56 | u32 | writer_pid | |
| +60 | u32 | state | 0 running, 1 parked |

Gate section, offset 320 (writer: daemon; reserved, not written yet)

| off | type | field | meaning |
|---|---|---|---|
| +0 | u64 | seq | seqlock |
| +8 | u64 | req_seq | incremented to ask for a hold |
| +16 | u64 | window_us | requested hold length |
| +24 | u64 | deadline_mono_ns | the engine must resume by then whatever happens |
| +32 | u64 | request_mono_ns | when it was asked |
| +40 | u32 | writer_pid | |
| +44 | u32 | flags | reserved |

Bytes 368-511 are reserved (zero).

`paod_slack.h` is the single source of truth for this layout (the tables above and `slackshm.py`
mirror it); any change bumps the version. The arbiter reads only the forwarder
section. It keeps its own gate state in `/dev/shm/paod-gate/`, so the engine and gate sections
here are v1.0 layout reservations that may stay unused.

## Logs

`requests.jsonl` (one line per tracked request at completion): `rid`, `ep`, `stream`, `arr` (wall),
`arr_m` (s since forwarder start, monotonic), `max_tokens`, `n`, `n_usage`, `n_multi`, `ttft`,
`tpot`, `e2e`, `status`, `disc` (client went away), `err`, `ph` (prompt hash), `nch`, `tok`
(chunk times relative to arrival). `series-<tier>.jsonl`, one line per 5 ms tick: `t`, `h` (hold ms),
`hm` (maxtok hold ms), `b` (bind kind), `inf`, `w`, `lost`, `tr` (TTFT reserve ms), `g` (gap ms).
