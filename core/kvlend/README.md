# kvlend: lending free GPU memory to tests

A serving engine reserves most of its GPU for the KV cache, and at low and medium load much of that cache is free
(vLLM 0.34 serving Llama-3.1-8B on a 96 GB RTX PRO 6000 keeps 58.6 GiB of KV cache: 7,504 blocks of 64 tokens). kvlend
lends free KV-cache memory to tests that need more memory than the card has free, and takes it back at once when the
service needs it. It can also lend the memory a PyTorch training job keeps cached but unused while the job pauses.

The engine or training job runs unchanged: no code, setting, argument or launch command changes. Nothing is copied:
the physical memory under free KV blocks is unmapped and later mapped again at the same virtual addresses, so the
engine's pointers and CUDA graphs stay valid.

## Files

| File | What it does |
|---|---|
| `kvlend_host.c`, `kvlend.map` | `core/build/libpaod_kvlend.so` (`make -C core`), preloaded into the engine after `libpaod_host.so`. Builds the engine's device memory from separately mapped chunks, and unmaps or maps chunks on request. |
| `adapter/sitecustomize.py` | The adapter inside vLLM 0.34: finds the KV cache, picks free blocks, keeps lent blocks out of vLLM's block pool, takes everything back when the service needs it. Loads the next two modules where they apply. |
| `adapter/sglang_lend.py` | The same for SGLang, loaded when SGLang's scheduler module is imported. |
| `adapter/train_lend.py` | The training side: gives the memory PyTorch keeps cached back to the driver when the daemon asks. |
| `adapter/kvlend_proto.py` | The file protocol with the daemon: `state.json`, `cmd-<seq>.json`, `cmdseq` and `adapter.log` in a control directory. |
| `adapter/kvlend_units.py` | Chunk arithmetic: the range of block (or token) ids each chunk covers, and which chunks can be lent. |
| `tools/` | Mock and offline tests, a simulator, end-to-end scripts (see Tests). |

## Requirements

- vLLM 0.34 or SGLang 0.5 on one GPU (`--kv-lend` refuses a `--service` that spans cards). The adapters patch scheduler
  internals of these versions.
- vLLM: its default extensible KV cache, or `--no-enable-extensible-kv-cache`; every block of the pool must be backed
  by memory when the adapter starts. SGLang: pools with separate K and V buffers per layer (MHA) only.
- Not covered: engines that export KV memory to other processes (disaggregated serving, KV connectors that register
  memory), since export of memory made of chunks is refused.
- One lending engine per card; a card lends from its engine or from a training job, not both. The training side needs
  the node-wide installation and one PyTorch process per card.

## Use

**Node-wide.** Build with `make -C core`. Root lists both libraries in `/etc/ld.so.preload`, the host library first,
with the absolute paths of the build output (`<checkout>/core/build/libpaod_host.so`, then
`<checkout>/core/build/libpaod_kvlend.so`). Engines and training jobs are then started as always, by anyone:

    python3 core/paodd.py --gpu 0 --kv-lend 0 ...        # or --train-lend 0: the training job on card 0 lends
    vllm serve MODEL ...                                   # or python -m sglang.launch_server --model-path MODEL ...
    core/paod-run --gpu 0 --mem 60000 --may-borrow --timeout 120 -- python bench.py

The libraries are then in every process and act only where they should. In tests the daemon starts (`PAOD_ROLE=guest`
or `PAOD_GPU` set) neither acts, and `KV_VMM_OFF=1` turns `libpaod_kvlend.so` off in any process. That library builds
memory from chunks only on cards marked by `<gate dir>/kvlend-<GPU UUID>` (`trainlend-<GPU UUID>` for training),
which the daemon creates with mode 1777 so that the engine may run as any user; the gate directory is `$PAOD_DIR`,
default `/dev/shm/paod-gate`.

While any card lends, the library puts the adapter (`../kvlend/adapter` from its own directory, or `kvlend-adapter`
next to it) in front of `PYTHONPATH` of every Python process, unless `PAOD_KVLEND_NO_PY` is set. The adapter, a
`sitecustomize` module (an environment's own one still runs), acts only in a process that imports vLLM's or SGLang's
scheduler or trains on a card that lends from training. On a card that does not lend it stays silent; if it cannot
lend for another reason (another engine already lends there, for example), it leaves the engine alone and says why
once on stderr.

**Through `paod-run`, without installation:**

    python3 core/paodd.py --gpu 0 --service 8000:8001:interactive:0 --kv-lend 8001
    core/paod-run --host --kv-lend 8001 -- vllm serve MODEL --port 8001

The daemon preloads `libpaod_kvlend.so` after `libpaod_host.so`, sets `PAOD_KVLEND_DIR` to the control directory
`<run-dir>/kvlend-8001` and puts the adapter on `PYTHONPATH`, for that process only.

**Tests on lent memory.** `paod-run --mem MIB --may-borrow` declares the memory a command needs; what does not fit into
the card's free memory (keeping `--lend-keep-mib` free) is lent before the command starts. Give a `--timeout`: lent KV
memory goes only to commands with a time limit of at most `--lend-max-s`, and without one a command gets the daemon's
`--guest-timeout` (900 s by default). `paod-run --status` shows the state of every lending card; the adapter logs to
`adapter.log` in its control directory, and the daemon records every reclaim in `<run-dir>/jobs.jsonl`.

## How lending works

**Chunks.** On a lending card the library answers `cuMemAlloc` of at least `KV_VMM_MIN_MB` with a reserved range backed
by chunks, and the engine's own virtual-memory calls (`cuMemCreate`, `cuMemMap` and the calls that follow, as vLLM
makes them for its default KV cache) with handles of its own made of chunks. Chunks are `KV_VMM_CHUNK_MB` large, with
2 MiB chunks for the rest of an allocation. Lending unmaps the chunks lying wholly inside the lent ranges. Giving back
maps fresh memory under every hole touching them, all or nothing: if the card lacks the memory, nothing changes and
the adapter tries again 2 ms later.

**vLLM.** In the default layout each layer has a segment of the KV cache, with block b at a fixed stride. A chunk can
be unmapped only when every block with bytes in it is lent, so the adapter lends whole pieces: a piece is the range of
block ids one chunk covers, the same in every layer. With Llama-3.1-8B an 8 MiB chunk covers 32 blocks; vLLM maps the
first 2 MiB of each layer by itself, so the pieces start at block 8. A piece is lent when all its blocks are in vLLM's
free queue, the piece whose newest block has been free longest first (the queue is in eviction order). Its blocks
leave the pool and lose their prefix-cache entries; its chunks are unmapped a few scheduling steps later, when no work
in flight can touch them. vLLM's `kv_cache_usage_perc` does not count lent blocks as used.

The adapter lends at most the free blocks, less what queued prompts still need, less a reserve (one maximum-length
request plus 64 blocks, so it grows with `--max-model-len`) and a margin (a quarter of the reserve, at least 64
blocks). Unmapping runs about 64 driver calls at a time and waits while prompts not yet computed need more blocks than
the margin, since a prefill and unmapping slow each other down; one part every 2 s goes ahead regardless.

**SGLang.** K and V of every layer are separate buffers, and the free pool is a list of token (or page) ids. The key
and value buffers of a layer share one allocation, so their pieces are offset and overlap; lending the highest free
pieces first (the allocator hands out the lowest first) frees nearly all the memory of the ids taken. Memory held only
by the prefix cache counts as free, since SGLang evicts it when it needs memory; when the free list alone is short, the
adapter first evicts the coldest cached prefixes through SGLang's own eviction. SGLang's pool statistics count lent ids
as available. The reserve is the longest allowed input plus 4096 tokens, the margin a quarter of that, at least 4096.

## Taking memory back

At every scheduling step the adapter counts the blocks the requests in the engine still need for their prompts. When
blocks are lent and the free blocks less that demand fall under the reserve, a reclaim starts:

1. The adapter raises `reclaim_seq` in `state.json`. The daemon checks the file every 5 ms and stops every test on lent
   memory of that card at once: SIGKILL to its process group, or SIGTERM first with `--reclaim-grace-ms`.
2. A helper thread maps memory again as it comes free, a first batch (128 blocks), then larger ones (512). Each batch
   goes back to the pool as soon as it is mapped. Unmapping still queued for a lend is dropped.
3. If no memory has come back after `PAOD_KVLEND_FALLBACK_KILL_S`, the adapter kills the tests itself.

The caller sees `paod-run: attempt N stopped: the service took its memory back; its output above does not count`. The
daemon starts the command again once the card can lend again (at the earliest `--lend-cooldown-s` later), at most
`--max-restarts` times; each attempt finds its number in `PAOD_ATTEMPT`. A command that cannot be completed this way,
or whose lend is refused, ends with exit status 75. The daemon judges whether a command fits only while the service
is not moving lent memory, because until then the card shows memory as free that belongs to the service. A lend that
comes out short is given back and tried again after 0.5, 1, 2, 4, then 8 s.

## Lending from a training job

A training job keeps its activation memory cached by PyTorch between steps; while it pauses (a checkpoint, an
evaluation, a wait for data) that memory is unused. With `paodd.py --train-lend CARD`:

- The daemon reads the job's count of submitting calls in the card's gate block (kept by `libpaod_host.so`). No
  submitting call for `--train-idle-s` is a pause; the median of the last pauses is the usual pause. Nothing is lent
  before the first pause has ended.
- A test that does not fit beside the job (counting what the job gave away as taken) waits for a pause, and runs only
  if its time limit is at most `--train-guest-frac` of what is left of the usual pause.
- The daemon sends `release`; the hook in the job calls `torch.cuda.empty_cache()`; the test runs on what came free.
- When the job submits work again, the daemon stops the tests on that card at once. If an allocation of the job fails
  for lack of memory first, the library writes `<dir>/need` (the daemon then stops them) and waits for the memory, at
  most `KV_VMM_NEED_WAIT_S`, before it tries once more. The hook stops the tests itself after
  `PAOD_TRAINLEND_FALLBACK_KILL_S` if the daemon has not.

## Options and environment variables

Daemon (`core/paodd.py`); `paod-run --max-restarts K` overrides `--max-restarts` for one command:

| Option | Default | Meaning |
|---|---|---|
| `--kv-lend CARD` or `PORT` | | the engine on this card (node-wide), or of this `--service` engine port, lends |
| `--train-lend CARD` | | the training job on this card lends its cached memory |
| `--lend-max-s S` | 300 | lent KV memory only for commands with a time limit of at most S |
| `--lend-keep-mib MIB` | 1024 | free memory kept on the card besides the command's need |
| `--lend-wait-s S` | 300 | how long a command waits for the card to be able to lend before it is refused |
| `--lend-cooldown-s S` | 10 | no new lending on a card for S after its memory was taken back |
| `--max-restarts N` | 2 | how often a stopped command is started again |
| `--reclaim-grace-ms MS` | 0 | KV lending: SIGTERM first, SIGKILL MS later; 0 means SIGKILL at once |
| `--train-idle-s S` | 2 | no submitting call for this long is a pause of the training |
| `--train-guest-frac F` | 0.5 | share of the pause left that a command's time limit may take |

Environment of the engine or training job (`KV_VMM_*` for the library, `PAOD_*` for the adapters):

| Variable | Default | Meaning |
|---|---|---|
| `KV_VMM_CHUNK_MB` | 8 | chunk size in MiB, a power of two from 2 to 1024 |
| `KV_VMM_MIN_MB` | 32 | smallest `cuMemAlloc` (and smallest exportable `cuMemCreate`) built from chunks |
| `KV_VMM_REFILL_RESERVE_MB` | 64 | free memory a refill leaves on the card |
| `KV_VMM_HOOK_NATIVE` | 1 | 0: pass the engine's own virtual-memory calls through (vLLM's default cache is then not lent) |
| `KV_VMM_NEED_WAIT_S` | 30 | how long a failed allocation of a training waits for its memory |
| `KV_VMM_LOG` | | a file that gets one line per region made or freed |
| `PAOD_KVLEND_RESERVE_BLOCKS`, `PAOD_KVLEND_RESERVE_TOKENS` | see above | free memory always kept |
| `PAOD_KVLEND_BUSY_BLOCKS`, `PAOD_KVLEND_BUSY_TOKENS` | the margin | unmapping waits while prompts not yet computed need more |
| `PAOD_KVLEND_BATCH`, `PAOD_KVLEND_SGL_BATCH_TOKENS` | 512, 131072 | memory moved per batch |
| `PAOD_KVLEND_FIRST`, `PAOD_KVLEND_SGL_FIRST_TOKENS` | 128, 32768 | first batch of a reclaim |
| `PAOD_KVLEND_GUARD_STEPS` | 3 | scheduling steps between taking blocks and unmapping them |
| `PAOD_KVLEND_FALLBACK_KILL_S`, `PAOD_TRAINLEND_FALLBACK_KILL_S` | 5, 5 | the adapter or the training hook stops the tests itself after this |
| `PAOD_KVLEND_DUMP_FREE=PREFIX` | | vLLM test aid: free block ids to `PREFIX.NNNN.json` every `PAOD_KVLEND_DUMP_EVERY_S` (5) s |

## Tests

    bash core/kvlend/tools/mock/run_mock.sh         # CPU only: library bookkeeping on a mock driver (gcc, python3)
    python3 core/kvlend/tools/t_units_offline.py    # CPU only: the adapters' chunk arithmetic and choices (numpy)
    python3 core/kvlend/tools/sim_kv_frag.py        # CPU only: simulated vLLM block pool, what each chunk size lends
    LD_PRELOAD=$PWD/core/build/libpaod_host.so:$PWD/core/build/libpaod_kvlend.so python3 core/kvlend/tools/t_compose.py
                                                    # driver, no GPU work: which library each driver lookup reaches

`run_mock.sh` covers 2 and 8 MiB chunks, the node-wide installation and a training allocation that waits for memory.
On one idle card, scripts in `tools/` (`PY`: a Python with the engine or PyTorch; `MODEL`: a model directory):

| Script | What it runs |
|---|---|
| `t_kvlend_daemon.sh CARD` | The daemon's side with `fake_adapter.py` and `fake_guest.py`, no GPU work: reclaim and restart, no restart, time limit too long, fits without lending, more than can be lent, no `--may-borrow`. `MEM_MIB` must exceed the card's free memory. |
| `t_kvlend_e2e.sh CARD LABEL [GUEST_MIB] [GUEST_S] [BURST_N] [--no-guest]` | An engine through `paod-run --host --kv-lend`, a closed-loop load, a test on lent memory (`mem_guest.py`), then a burst of long prompts that takes the memory back. `ENGINE=sglang` (with `SPY`) for SGLang. |
| `t_kvlend_node.sh CARD LABEL ...` | The same with the node-wide installation, emulated in a private user and mount namespace; the engine starts with its own command. |
| `INNER=t_trainlend_e2e.sh t_kvlend_node.sh CARD LABEL ...` | The training side: `train_job.py`, a plain PyTorch training with pauses (`TRAIN_PAUSES`), and tests during them. |
| `t_kvfrag_e2e.sh CARD LABEL CONC:SECONDS ...` | How free blocks scatter under load (`t_frag_load.py`); read the dumps with `sim_kv_frag.py --dumps` and `t_units_offline.py --dumps`. |

## Indicative numbers

Llama-3.1-8B, a closed-loop load, a test that needs about 42 GiB more than the card has free, then a burst of 16
prompts of 12,000 tokens. No request failed and no engine reported a CUDA error.

| Setup | Result |
|---|---|
| vLLM, H200, 8 MiB chunks | 42 GiB lent in 1.2-2.1 s; first batch back 0.7 s and all 2.1 s after the burst; the burst's first tokens 0.3-0.45 s later than without a test |
| vLLM, RTX PRO 6000 | test stopped 2-4 ms after the reclaim started; with a test that holds the memory without computing, the burst's first tokens as without a test |
| SGLang, H200 | 44 GiB lent; all back 2.5 s after the burst |
| vLLM, H200, 32 streams of 256-4096-token prompts | of 49 GiB free, whole free chunks held 12 GiB (8 MiB chunks), 20 GiB (4 MiB) or 29 GiB (2 MiB) |
| vLLM, H200, chunk size | lending 45 GiB took 1.6 s with 8 MiB chunks, 3.3 s with 4 MiB, 21 s with 2 MiB |
| PyTorch training, RTX PRO 6000 | a release freed 31.5 GiB in 0.09-0.16 s; the training's total time changed by about 0.1 % |

## Limitations and known issues

- A stopped attempt's output has already been printed; it is marked void, not removed, and the command starts over.
- The reserve covers one maximum-length request; demand counts prompts, not tokens still to be generated.
- vLLM: lent blocks lose their prefix-cache entries; the effect on hit rates has not been measured.
- Under a lasting moderate load the blocks in use scatter and less and less can be lent; blocks are not moved
  together. Smaller chunks lend more then, but lending and taking back take longer.
- Under a steady heavy load a lend is slow (one part every 2 s) and may run past `--lend-wait-s`.
- SGLang: an evicted prefix need not complete a chunk, so the lendable figure counts only a share of the evictable
  tokens (what evicting gave in earlier lends), and a lend can come out short.
- With more than one test per card (`--guests-per-gpu`), memory just lent to one test and not yet allocated by it can
  be counted as free for another.
- `--mem` is not enforced: a test that allocates more than it declared can take memory the service cannot get back,
  because only tests on lent memory are stopped.
- Engine features that release or remap the KV cache on their own, such as freeing it for a weight update, are not
  coordinated with lending.
- The adapter's own fallback stop works only if the engine's user may signal the test's processes.
- vLLM's start-up memory check can fail when free memory on the card rises while vLLM profiles; start it again.
