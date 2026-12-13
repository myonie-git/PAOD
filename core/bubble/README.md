# Training waits (`libppb2.so`)

The ranks of a data-parallel or pipeline-parallel training job wait for each other in every step: a pipeline stage
waits for its neighbour's activations or gradients, and a data-parallel rank that reaches the gradient all-reduce
before the slowest rank waits for that rank. Meanwhile the rank's GPU has nothing to do.

`libppb2.so` is preloaded into the job's processes and interposes NCCL. It measures how long each rank waits in every
receive and collective. When a test (a guest) waits for a window on one of the job's GPUs and a wait is long enough,
the library holds the rank in front of the NCCL call it would wait in anyway, drains the GPU (`cuCtxSynchronize`) and
lends it to the guest as an exclusive window. When the wait ends, it closes the window, gives the guest a short grace
period to leave, and makes the real call. Under the node daemon (`core/paodd.py --bubble`), tests get these windows
through the ordinary window interface (`paod.Window`, `paod.run_trials`); neither the tests nor the job change.

## How it works

**Interception.** The library hooks `ncclCommInitRank`, `ncclCommInitRankConfig`, `ncclCommInitRankScalable`,
`ncclCommSplit`, `ncclCommDestroy`, `ncclCommAbort`, `ncclGroupStart`, `ncclGroupEnd`, `ncclSend`, `ncclRecv`,
`ncclAllReduce`, `ncclReduce`, `ncclBroadcast`, `ncclBcast`, `ncclAllGather` and `ncclReduceScatter`. It finds NCCL
and the CUDA driver at run time (`libnccl.so.2`, `libcuda.so.1`), so it needs no NCCL or CUDA headers; the prototypes
it uses are the same in NCCL 2.27 and 2.30. A communicator is known across processes by a hash of its `ncclUniqueId`
(for a split: of the parent, the split's index and the color). Communicators of more than 8 ranks or made by unhooked
calls (such as `ncclCommShrink`), and unhooked collectives (such as `ncclAlltoAll`), pass straight through. Shared state
lives in a POSIX shared memory of about 3.5 MiB (`PP_BUBBLE_SHM`), in which each GPU of the job is a slot (0 to 7).

**Measurement and prediction.** A poller thread per process watches CUDA events: a send's data ready at the sender,
the receiver's own preceding work finished, each rank arrived at a collective. A receive's wait runs from "own work
finished" to "data ready at the sender", a collective's from this rank's arrival to the last rank's. Waits are counted
per slot as pure receive (`recv`), group with sends and receives (`sr`) or collective (`coll`). Each call site keeps
an estimate of its wait. In a pipeline a site is the pattern of the last four point-to-point groups (send or receive,
to the higher or the lower neighbour), and a collective's site is its place after the last such group, so a call has
the same site in every step. The first measurement sets the estimate; a shorter one moves it halfway down, a longer
one a quarter of the way up. A site is not lent before it has been measured, so the first steps are not lent.

**Holding.** A hold needs `PP_BUBBLE_HARVEST=1`, a guest waiting on the slot (inside `pp_guest_wait_window`, heartbeat
younger than 20 ms), a peer that is not ready, an estimate of at least `PP2_MIN_US` + `PP2_MARGIN_US`, and a hold kind
that has not failed open. The rank drains its GPU, checks the peer again, and opens a window that ends at the estimate
minus the margin. It holds until the peer is ready, closes the window, waits up to `PP2_GUEST_GRACE_MS` for the guest
to leave (then revokes the window and ignores the guest's late end call), and makes the real call. Every hold is
bounded by `PP2_HOLD_MAX_MS`; after three timeouts of one kind, the process stops holding that kind (fail open).

| Hold kind | Where | Enabled by | Ends when |
|---|---|---|---|
| Pure receive | a group with one receive and nothing else | harvesting | the sender's data is ready |
| Send+receive | one send and one receive, same peer and communicator | `PP2_COMBINED=1` (default) | the data is ready, or the peer needs this rank's send first |
| Collective gate | a collective outside a group, or alone in one | `PP2_GATE=1` | every other rank has reached it (the last rank never holds) |
| Data-parallel step | a step's first all-reduce, in a process without point-to-point groups | `PP2_GATE=1 PP2_SLACK=1` | the plain or the slack rule (below) |

A holder spins and re-checks every 20 µs (`PP2_SPIN=1`, default), as NCCL's own wait keeps the thread on its core.
Sleeping holds (`PP2_SPIN=0`) let a governor such as `schedutil` slow the core down, which made steps 1.2 to 1.9 %
longer with 4 microbatches per step on 4x H200. Do not pin a guest to a holder's core. `PP2_EARLY=1` ends a hold at the
window's deadline once no guest is inside, so the real call is posted about one margin before the predicted arrival.

**Send+receive release.** Holding {send s, receive u} also delays s, which is safe only if the peer does not need s
before it can produce u. Each receiver publishes the sequence number it awaits and that of its own send to the same
peer in the same group; a holder releases as soon as the peer awaits s from a group whose send to it is not exactly u.
Releasing only when that group sends nothing at all is not enough: on the CPU mock's pattern `adv2` (peer = {send t,
receive s}, compute, {send u}; this rank = {receive t}, compute, {send s, receive u}) that simpler rule, selected with
`PP2_TEST_FLAG_RULE=1`, blocks until the hold limit and fails open.

### Data parallelism

A process without point-to-point groups, such as a PyTorch DDP rank, keys its collective sites by their phase in the
periodic call sequence of their communicator (`PP2_DP_PERIOD=1`, default). Each call has a signature (kind, count,
data type, op, root); the period P is the smallest with which the last max(2P, 128) signatures repeat. Until a period
is found, calls are measured but never held; a call that breaks it (a loss reduction every n steps) restarts the
search. With DDP the period is found within a few steps.

DDP calls the gradient all-reduces from the autograd thread and runs them on their own stream, so a rank that is
ahead keeps computing its backward pass and waits for the others at the end of the step. Holding it at the step's
first all-reduce moves that wait to the front, where the GPU is empty. This is free only for a rank that would have
waited at the end anyway. The library finds the first all-reduce from two averages per phase (host time since the
previous call, GPU time since the previous collective became ready; a step boundary is long on both). Both rules
below need `PP_BUBBLE_HARVEST=1 PP2_GATE=1 PP2_SLACK=1`, a waiting guest and `PP2_SLACK_WARM` recorded steps, and both
end a hold when the last other rank arrives (slack rule: unless `PP2_SLACK_TIE=0`): from then on that rank's
all-reduce waits for the held one, and each millisecond held beyond it made the step 0.6 to 0.7 ms longer on 4x H100.
Without `PP2_SLACK`, the collective gate holds a data-parallel rank at any collective with a long enough estimate
(`PP2_LEASE_US`: in renewed leases), whether or not the rank has more work left than the late one, so it can lengthen
steps.

**Plain rule** (`PP2_SLACK_WAIT=1`, the daemon's default). The rank drains at the first all-reduce and holds until the
last other rank has arrived, in leases of `PP2_SLACK_GRACE_US` renewed while a rank is missing. It does not hold when
it arrives last, when its host is behind in this step (host time to the call above 1.5 times the 10th percentile of
its last 48 steps), or when steps like this one never ended before the others'. It lends nearly the whole wait when
the last rank to arrive also has the most work left (longer inputs, a slower GPU).

**Slack rule** (`PP2_SLACK=1` alone). A rank holds only while its predicted end of the step stays before the others'.
Each rank publishes when it reached the first and the last all-reduce of each step and a table of its recent steps,
and records its slack after each step (the latest end of the others minus its own). A step is judged by earlier steps
with a similar host time to the first call (within 12.5 % or 1 ms); fewer than 3 of them, or none that ended before
the others', mean no hold. A drain costs the rank its host's lead over its GPU, so it drains only with slack to spare,
with steady slack, or while a rank is missing if the drain is cheap (the GPU is already at the call, or the drain
cost is at most `PP2_SLACK_PEN_US`), after waiting up to `PP2_SLACK_CALLWAIT_US` for the others' calls. It then holds
until B - need: B is the latest lower bound of the others' ends, need its own longest remaining time plus
`PP2_SLACK_SAFETY_US` and an adaptive margin (no hold under `PP2_SLACK_COMMIT_US`). Steady slack (at least 32 recent
steps, the least at least 0.6 of the median, the most at most 1.5 times the least) is held without that bound, minus
the margin, if it is at least `PP2_MIN_US`. While a rank is missing, the GPU is lent for up to `PP2_SLACK_GRACE_US`.

## Build and run

    make -C core           # everything, including core/build/libppb2.so
    make -C core bubble    # only the library

Under the node daemon:

    python3 core/paodd.py --gpu 0 --gpu 1 --gpu 2 --gpu 3 --bubble 0+1+2+3 &      # these GPUs run one job
    core/paod-run --host --bubble -- torchrun --nproc-per-node=4 train.py ...    # the job, unchanged
    core/paod-run --gpu 2 -- python bench.py                                    # a test on one of its GPUs
    core/paod-run --status                                                       # per GPU: holds, time held and lent

`--bubble CARDS[=plain|slack]` names 2 to 8 managed GPUs, joined with `+`, each once; with several groups,
`paod-run --host --bubble --gpu N` names a GPU of the job's group. It needs `--guests-per-gpu 1` (the default). The
daemon preloads `libpaod_host.so` and `libppb2.so` into the job, so its ranks also stay ordinary hosts of the arbiter's
gate. It sets `PP_BUBBLE_SHM` (`/paod-bubble-<uid>-<index of the first GPU>`, emptied for each new job),
`PP_BUBBLE_CARDS` (the group's GPU UUIDs) and the rule: `plain` (default) is `PP_BUBBLE_HARVEST=1 PP2_GATE=1
PP2_SLACK=1 PP2_SLACK_WAIT=1 PP2_TRACE_COLL=0`, `slack` the same without `PP2_SLACK_WAIT`; a variable already set in
the job's environment wins. The data-parallel rules act only in processes without point-to-point groups, so a
pipeline-parallel job gets its receive, send+receive and collective holds from the same settings. A guest on one GPU
of a group gets the `PAOD_BUBBLE_*` variables (see Environment); `--bubble-fallback-ms` sets the fallback time.

Installed for the node, the job does not need `paod-run` at all. Root lists `libpaod_host.so` and then `libppb2.so` in
`/etc/ld.so.preload`, and the training job is started as always, by anyone:

    torchrun --nproc-per-node=4 train.py ...                                    # unchanged, no paod-run

The daemon writes the settings above for each GPU of a group to `<gate dir>/bubble-<GPU UUID>` (gate dir `$PAOD_DIR`,
default `/dev/shm/paod-gate`), and removes them when it stops. A process without `PP_BUBBLE_SHM` in its environment
reads the file of its GPU at its first NCCL call; with no file there (a GPU outside every group), every call passes
straight through. Burst tests started by the daemon (`PAOD_ROLE=guest`) never act as ranks, so a test's own NCCL calls
pass through as well. The shared memory is not emptied between jobs in this mode: restart the daemon between jobs if
a job leaves its communicators behind (see Limitations).

Without the daemon:

    rm -f /dev/shm/ppb-job                    # no state from an earlier run
    LD_PRELOAD=$PWD/core/build/libppb2.so PP_BUBBLE_SHM=/ppb-job \
      PP_BUBBLE_CARDS=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0,1,2,3 | paste -sd,) \
      PP_BUBBLE_HARVEST=1 PP2_GATE=1 PP2_SLACK=1 PP2_SLACK_WAIT=1 torchrun --nproc-per-node=4 train.py ...

A GPU's slot is then its place in `PP_BUBBLE_CARDS`. Guests use the direct API below, or the guest library with the
`PAOD_BUBBLE_*` variables set by hand; without an arbiter, a request that finds no job returns `PAOD_UNMANAGED`.

## How a guest gets these windows

Every window request of the guest library (`paod_window_begin`, `paod.Window`, `paod.run_trials`, segmented and
automatic windowing) first looks for a wait of the job (`core/guest_bubble.h`):

1. If no process of the job is registered and alive on this GPU, the request goes to the arbiter as on any GPU.
2. Otherwise the guest waits for a wait of the job with at least the requested minimum left (and at least
   `PAOD_BUBBLE_MIN_US`) and takes it as the window. The grant's `source` is `SRC_WAIT` (`PAOD_SRC_WAIT` in C).
3. If no such wait comes for `PAOD_BUBBLE_FALLBACK_MS`, this one request goes to the arbiter (`SRC_GATE`), which stops
   the whole job at the gate for the window. The fallback time bounds that cost to one window per period per GPU.

The length of a window from a wait is not known when it opens. Under the plain rule it comes in leases of
`PP2_SLACK_GRACE_US` (4 ms), so the guest sees 2 to 4 ms left at any time, and `paod_window_remaining_ns` drops to zero
when the last rank arrives. A trial must fit into what remains. A test whose trial is longer advances only through
the fallback, and so does a test on the slowest GPU, whose rank arrives last and has no wait. A longer lease admits
longer trials; the job then waits up to one lease for the trial in flight.

The window is exclusive because the rank is held in front of its NCCL call with its GPU drained. The guest library
checks this: it reads the submission counters of the GPU's gate hosts when it takes the window and again before it
gives it back, while the rank is still held. Activity sets `PAOD_WF_HOSTACT`, a changed set of hosts `PAOD_WF_HOSTSET`,
a window the job took back `PAOD_WF_REVOKED`; `run_trials` drops the trials of such windows. Clock, power and
temperature are not read for these windows. `paod.bubble_info()` (C: `paod_bubble_info`) counts windows from waits,
revoked windows and fallbacks.

**Direct API.** A guest can also load `libppb2.so` itself with `RTLD_LOCAL` (ctypes' default, so its hooks do not apply
to it), set `PP_BUBBLE_SHM` and use its slot, as `tests/dp/guest.py` does. `int pp_guest_wait_window(int slot, uint64_t
min_need_ns, uint64_t timeout_ms, uint64_t *rem_ns)` returns 0 when a window with at least `min_need_ns` left was taken
and -110 on timeout; only a guest inside this call counts as waiting. `pp_guest_remaining_ns(slot)` gives the time left
(0 once the window is closed or revoked); `pp_guest_end_window(slot, used_ns)` gives it back and counts `used_ns` as
lent. `pp2_window_cat`, `pp2_window_grant_ns`, `pp2_get_stats`, `pp2_stats_fields`, `pp2_hist_dims`,
`pp_get_rank_stats` and `pp2_guest_busy` report on windows and statistics.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `PP_BUBBLE_SHM` | `/pp_bubble_default` | shared-memory name, the same for the job and its guests |
| `PP_BUBBLE_CARDS` | unset | the job's GPUs as `GPU-…` UUIDs, comma-separated, in slot order; a GPU not listed has no slot. Unset: the slot is the CUDA device ordinal |
| `PP_BUBBLE_HARVEST` | off | `1` enables holding and lending |
| `PP2_MEASURE` | `1` | `0` turns measurement off (ignored with harvesting); with both off, everything passes through |
| `PP2_COMBINED` | `1` | `0` never holds send+receive groups |
| `PP2_GATE` | `0` | `1` enables collective holds (the gate and the data-parallel rules) |
| `PP2_MIN_US` | `4000` | shortest window worth lending |
| `PP2_MARGIN_US` | `2000` | subtracted from the estimate for the window's deadline |
| `PP2_HOLD_MAX_MS` | `3000` | limit of every hold |
| `PP2_GUEST_GRACE_MS` | `50` | how long a closed window waits for its guest before revoking it |
| `PP2_SPIN` | `1` | holders spin; `0` sleeps on a futex |
| `PP2_EARLY` | `0` | `1` ends a hold at the window's deadline once no guest is inside |
| `PP2_DP_PERIOD` | `1` | key data-parallel collective sites by period phase; `0` turns this and the data-parallel rules off |
| `PP2_LEASE_US` | `0` | estimate gate: grant windows in leases of this length; `0`: one grant of estimate minus margin |
| `PP2_SLACK` | `0` | `1` decides data-parallel holds by the slack or plain rule |
| `PP2_SLACK_WAIT` | `0` | `1` selects the plain rule |
| `PP2_SLACK_GRACE_US` | `4000` | lease of the plain rule; longest window of the slack rule while a rank is missing |
| `PP2_SLACK_WARM` | `6` | recorded steps before the first hold |
| `PP2_SLACK_SAFETY_US` | `1500` | margin between a rank's predicted end and the others' |
| `PP2_SLACK_COMMIT_US` | `500` | slack rule: shortest hold worth starting |
| `PP2_SLACK_PEN_US` | `2000` | slack rule: largest drain cost at which a rank still drains while a rank is missing |
| `PP2_SLACK_CALLWAIT_US` | `1500` | slack rule: how long a rank waits at its call for the others' calls |
| `PP2_SLACK_TIE` | `1` | slack rule: end a hold when the last other rank arrives; `0`: at the predicted end |
| `PP2_SLACK_FLOOR_PCT` | `75` | slack rule: lower limit of the scaling that bounds a rank that has not called yet |
| `PP2_SLACK_NOHOLD` | `0` | slack rule: `1` decides and records but never holds (the rank still drains) |
| `PP2_SLACK_FORCE_US` | `0` | slack rule, diagnostic: hold exactly this long after the rank's arrival |
| `PP2_TRACE` | unset | path prefix of the data-parallel traces, written at exit |
| `PP2_TRACE_COLL` | `1` | `0` leaves out the per-collective trace |
| `PP2_DEBUG` | unset | path prefix of a log per process, `PREFIX.<pid>.log` |
| `PP2_TEST_FLAG_RULE` | `0` | test only: the simpler send+receive release rule |
| `PAOD_BUBBLE_LIB`, `PAOD_BUBBLE_SHM`, `PAOD_BUBBLE_SLOT` | set by the daemon | guest side: the library, the job's shared memory, this GPU's slot |
| `PAOD_BUBBLE_FALLBACK_MS` | `2000` | guest side: ask the arbiter after this long without a wait; `0`: never |
| `PAOD_BUBBLE_MIN_US` | `300` | guest side: least time a wait must have left to be taken |
| `PAOD_KILL_OVERRUN_US` | unset | guest side: a guest still inside a wait this long after the job took the GPU back ends itself (SIGKILL); the daemon passes the arbiter's `--kill-overrun-us`, 1 s in the standard policy |

## Statistics and traces

    PP_BUBBLE_SHM=/ppb-job python3 core/bubble/ppb2_stats.py core/build/libppb2.so --slots 0,1,2,3 [--hist]

prints JSON per slot with a registered process, times in ms: measured waits (`meas_*`), holds and time held per kind
(`holds_*`, `hold_ms_*`), windows and time lent (`windows_*`, `lent_ms_*`), timeouts, fail-opens, `revoked`,
`site_overflow`, the data-parallel counters (`dp_locks`, `dp_breaks`, `lease_ext`, `sl_*`) and, with `--hist`, log2
histograms of the waits in µs. Under the daemon, `paod-run --status` shows a summary per GPU under `"bubble"`.
`PP2_TRACE=PREFIX` makes each data-parallel process write `PREFIX.slot<S>.rank<R>.c<C>.step.csv` (one line per step,
with `PP2_SLACK=1`; the `decision` codes are listed in `ppb2.c`) and `PREFIX.slot<S>.rank<R>.c<C>.coll.csv` (one line
per collective) at exit, with `CLOCK_MONOTONIC` times in ns. `PP2_DEBUG` logs registrations, timeouts and fail-opens.

## Tests

**CPU only.** `tests/mock/mock_gpu.c` stands in for NCCL and the CUDA driver, and `tests/mock/mock_pp.py` runs four
rank processes and mock guests; no GPU or PyTorch is needed. The scripts build what they need (`make -C core
bubble-mock`); `PPB2_LIB` and `PPB2_MOCK_DIR`, set together, select another build.

    core/bubble/tests/mock/run_mock.sh OUT [REPEATS]       # pipeline 1F1B, 13 scenarios
    ADV_ONLY=1 core/bubble/tests/mock/run_mock.sh OUT      # send+receive release, three adversarial patterns
    core/bubble/tests/mock/run_mock_dp.sh OUT              # data parallel, estimate gate, 7 scenarios
    python3 core/bubble/tests/mock/run_mock_dpa.py OUT [STEPS] [SCENARIOS] [MODES]     # slack rule, gate, control
    PP2_SLACK_WAIT=1 python3 core/bubble/tests/mock/run_mock_dpa.py OUT 60 slowcard,slowfwd,var,slowmode ctl,slack
    python3 core/bubble/tests/mock/run_mock_paod.py OUT [STEPS]    # guest library side, with and without an arbiter

Every scenario line must say `rc=0` and none `DEADLOCK` (in the `kill` scenario a guest kills itself inside a window
on purpose, and the shell reports it). `run_mock_paod.py` also checks its results and exits with 1 if one fails.

**On GPUs** (`tests/dp/`, PyTorch with CUDA; settings such as `CARDS` and `RULE` at the top of each script; a run
refuses to start on busy GPUs and stops if another process appears or a GPU passes 88 °C). `run_dp.sh NAME MODE
[train_ddp2.py options]` runs the library alone with guests on the direct API (modes `ctl`, `probe` after
`make -C core build/libdp_probe.so`, `measure`, `harvest`, `gatet`, `slack`, `slackm`). `run_dp_daemon.sh NAME MODE
[...]` runs under the daemon with guests on `paod.run_trials` (modes `ctl`, `host`, `guests`, `ref`, `gate`,
`gateguests`); `daemon_report.py RUN_DIR [REF_DIR]` summarizes such a run. In `train_ddp2.py`, `--slow-rank R
--slow-ms X` slows one rank, and `--duty-file F --duty-period N` switches the guests on and off every N steps, so that
a run is its own control.

`tools/cpu_keep.c` (`cpu_keep CPU [SECONDS]`) spins at nice 19 on one logical CPU so that `schedutil` keeps the core
at its top frequency; run it on the hyperthread sibling of the CPU a guest's timing thread uses.

## Typical cost

Four GPUs; step time against the same job without guests. Indications, not guarantees.

| Job | Holds | Lent | Step time |
|---|---|---|---|
| Pipeline, Megatron-LM, 4 stages, H200: 1F1B / interleaved 1F1B (overlapped P2P) | send/receive | about 25 / 11 % of the GPUs' time | about +0.1 / +0.3 % |
| Data parallel, one slower GPU or uneven lengths, H100 (NVLink) | plain / slack rule | 6 to 24 / 0 to 4 ms per step and GPU | +0.6 to +0.9 / about +0.3 % |
| Data parallel, new sequence lengths in every step, H100 | plain / slack rule | 18 / 6 ms | +1.6 / +1.3 % |
| Data parallel under the daemon, one rank 24 ms slower, RTX 2080 Ti (PCIe) | plain rule | 29 ms of a 130 ms step | about +0.9 % |

With no guest waiting nothing is held; the library's own cost was within run-to-run variation (a few tenths of a per
cent), except in a host-bound job that met new input lengths in every step (about 1 %).

## Limitations

- At most 8 ranks per communicator, 64 communicators per shared memory, 8 slots and 1024 pending measurements per
  process; beyond these, calls pass through or the measurement is dropped (counted).
- Holding assumes one NCCL stream per communicator and stream-ordered NCCL calls, as in PyTorch's ProcessGroupNCCL.
- A hold is free only when the host would block after posting the group anyway (PyTorch's
  `batch_isend_irecv(...).wait()`, Megatron-LM's default synchronous P2P). With overlapped P2P it also delays work the
  host would have enqueued; the estimate cannot see this, as it measures the NCCL stream's idle time.
- A mispredicted hold costs up to `PP2_HOLD_MAX_MS` (3 s); a kind fails open only after its third timeout.
- Data parallelism: only the wait built up by a step's first all-reduce is lent; later waits are split across the
  per-bucket all-reduces. Not yet tested: gradient accumulation, several data-parallel groups, more than 4 ranks.
- The slack rule lends little or nothing when input lengths change every step, and nothing with large batches, where
  it overestimates the cost of a drain. The plain rule costs most when the late rank is late only before the first
  all-reduce: +3 % on 4x RTX 4090 (PCIe), where the slack rule cost nothing measurable.
- Without `PP_BUBBLE_CARDS`, slots are CUDA device ordinals: a launcher that shows each rank only its own GPU puts all
  ranks into slot 0, and two jobs on the same GPUs need different `PP_BUBBLE_SHM` names.
- Run by hand, delete `/dev/shm/<name>` between jobs, or the new job continues in the old state. The daemon does this,
  except while a guest runs or waits on one of the job's GPUs; the new job then keeps the old statistics and
  communicator entries. A shared memory from a build with another layout makes the library pass everything through.
- Event completions are stamped up to 30 to 40 µs late (both ends of a measurement alike). A revoked guest that is
  still alive keeps running its kernels; the library can only stop counting it.
- Under the daemon: one guest command at a time per GPU of a group; a guest on several GPUs gets ordinary windows only;
  a GPU of a group cannot serve a `--service` or share a gate; clock, power and temperature are not checked for
  windows from waits.
