# Tools and tests

Everything here runs from the repository after `make -C core`. Each script says at its top what it checks and
which arguments it takes.

## Tools

| Tool | What it does |
|---|---|
| `paod-stat GPU-UUID [--wlog N]` | Counters, host and guest slots of a card, and the last N window records |
| `paod-wintest --gpu GPU-UUID ...` | A guest that asks for windows at a fixed pace and does nothing on the GPU: measures the control path |
| `paod-awake CPU [CGROUP [GATE-BLOCK]]` | Keeps a reserved core awake while a timing thread there waits for a window (started by the daemon) |
| `paod_bench.py OP.py --mode plain\|chunk\|window` | Times one KernelBench operator alone, in bursts, or inside windows |
| `loadgen.py run\|sweep\|summarize` | Open-loop load generator for an OpenAI-compatible server, with MLPerf-style latency criteria |
| `win_csv.py windows-GPU-....csv` | Summary of an arbiter window log (`paod-arbiter --log DIR`) |
| `trace_dump.py` | Decodes the output of `libpaod_trace.so`, a debugging library that records which driver functions a process calls |
| `host_up.sh` / `host_down.sh` | Start and stop a serving engine (vLLM or SGLang) in the background for the end-to-end tests |

## Tests without a GPU

```
core/build/t_auto_unit                          # automatic windowing state machine and window planner
python3 core/tools/t_capacity.py                # forwarder: capacity rule against a stand-in metrics page
python3 core/tools/t_bank_credit.py             # forwarder and arbiter: latency accounting and credit windows
python3 core/tools/t_held.py /tmp/held          # forwarder: accounting of the arbiter's holds (run from the repository root)
bash core/kvlend/tools/mock/run_mock.sh         # memory lending on a mock CUDA driver
python3 core/kvlend/tools/t_units_offline.py    # the engine adapters' choice of chunks to lend
bash core/bubble/tests/mock/run_mock.sh OUT     # training waits on a mock NCCL and CUDA (also run_mock_dp.sh)
```

## Tests on one idle GPU

These need a Python with PyTorch and CUDA (`PAOD_PY`, default `python3` where the script allows it, otherwise
`$PAOD_ENV/venv/bin/python`).

| Test | What it checks |
|---|---|
| `t_smoke.sh CARD` | The whole path with a stand-in service (`t_hostloop.py`): windows are granted, the service is held, the counters agree |
| `t_foreign.sh CARD` | A process that bypasses the gate marks the windows (`PAOD_WF_FOREIGN`), and only while it is there |
| `t_faults.sh CARD RUNDIR` | Failures: the service, the guest or the arbiter dies or hangs |
| `t_trials.py`, `t_auto_event.py`, `t_trial_records.py`, `t_overlap.py` | Trials planned in windows; automatic windowing from CUDA events; per-trial clean flags |
| `t_paged.sh`, `t_segpage.sh` | Pageable memory of a guest (`PAOD_PAGEABLE`), and segmented execution of a job that does not fit |
| `t_lend.py`, `t_memshare.py`, `t_room.py` | Weight lending and memory sharing between processes |
| `t_longop.py`, `t_e2e.py`, `t_acc.py` | Segmented execution of long work, end to end, with identical results |
| `t_parallel.py` | Several tests at once on one card |
| `t_twocard.py`, `t_allreduce.py`, `t_lend_multigpu.py` | Two cards |

## Tests with a real engine

These need a prepared environment in `PAOD_ENV`:

| Path | Contents |
|---|---|
| `$PAOD_ENV/venv/bin/python` | Python with vLLM (and PyTorch); override with `PAOD_PY` |
| `$PAOD_ENV/models/Meta-Llama-3.1-8B-Instruct` | The served model; override with `HOST_MODEL` |
| `$PAOD_ENV/data-llama31/prompts-first.jsonl` | Prompts for the load generator, one JSON object per line: `{"prompt": ..., "out_len": ...}`; override with `PAOD_DATA` |
| `$PAOD_ENV/ext/KernelBench` | A KernelBench checkout (operators in `KernelBench/level1`, sources in `src`) |

| Test | What it checks |
|---|---|
| `t_daemon.sh CARD LPORT UPORT RUNDIR RATE TIER OP "OPS"` | Daemon, forwarder and slack policy end to end, under load |
| `t_kbauto.sh CARD LPORT UPORT RUNDIR RATE "OPS"` | An unchanged KernelBench timing call alone, next to the service without windows, and in windows |
| `t_parallel_srv.py` | Several tests at once on a card that serves |
| `t_train_share.py` | Tests next to a training job (`t_train_host.py`) |
| `t_bg_eval.py` | An accuracy test sent through the service itself as background requests (`forwarder.py --background`) |
| `t_keeper.sh` | The reserved core is kept awake while a test runs |

`kb_level1_ops.txt` is the list of KernelBench level-1 operators the examples use as tests.
