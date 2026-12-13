# PAOD guide

How PAOD works, how to configure it, what it guarantees, and its limits. For a first run, see the
[README](../README.md).

## How a window happens

<p align="center"><img alt="How a window happens" src="../assets/window.svg" width="92%"></p>

1. A test asks for a window: explicitly (`paod.Window`, `paod.run_trials`), or automatically. With
   `PAOD_AUTO=1` the guest library finds timed trials from the test's CUDA events and puts all of the test's GPU
   work into windows.
2. The arbiter checks three things. Enough time must have passed since the last window. The service's recent
   p99 latencies must not be close to its limits. The slack published by the forwarder must cover the window.
3. The arbiter closes the gate of the card. From then on, every thread of the resident job stops before its next
   submission.
4. A keeper thread in the job's host library waits until no thread is inside a submitting call, synchronizes
   every context of the job on that card, and acknowledges. After the acknowledgement, the job has no work queued
   or running on the card.
5. The arbiter sizes the window as the smallest of three values: what the test asked for, the configured maximum,
   and the remaining slack minus overheads. It then grants the window.
6. The test runs. It releases the window when it is done; at the deadline, the arbiter takes the card back.
7. The arbiter reopens the gate. Only after that does it read the card's clock, power, temperature and
   clock-event reasons, and the list of processes on the card. It then writes the report: was the window
   exclusive, was it revoked, did any process that bypassed the gate hold the card.

## Components

| Part | Files | What it does |
|---|---|---|
| Host library | `core/host.c` → `libpaod_host.so` | Preloaded into the resident job. It stops submissions at a closed gate and drains and acknowledges. It also handles multi-GPU services, whose workers stop at the same point, and optional weight lending (`PAOD_LEND`). |
| Guest library | `core/guest.c`, `core/paod.h`, `core/paod.py` → `libpaod_guest.so` | Used by tests. It asks for windows, keeps all GPU work inside them under `PAOD_AUTO=1`, and records per trial whether its window was clean. It also offers segmented execution for work longer than a window (`PAOD_SEGMENT=1`), pageable memory (`PAOD_PAGEABLE=1`), and the planner for `run_trials`. |
| Arbiter | `core/arbiter.c` → `paod-arbiter` | One thread per card. It closes the gate, waits for the acknowledgements, sizes and grants windows, reopens the gate, and writes reports and the window log. |
| Forwarder | `forwarder.py`, `tracker.py`, `slackshm.py` | An HTTP relay in front of an OpenAI-compatible engine. It tracks every request and publishes in shared memory how long the service may be held now. The layout is in [`DESIGN.md`](../DESIGN.md) and `core/paod_slack.h`. |
| Node daemon | `core/paodd.py`, `core/paod-run` | Starts the arbiter and the forwarders, and starts every managed process. Services get the host library. Tests are queued per card and get the guest library, their card, reserved CPU cores and a time limit. |
| Memory lending | `core/kvlend/` → `libpaod_kvlend.so` | Lends a service's free KV-cache memory, or a training job's cached memory, to tests, and takes it back on demand. See [core/kvlend/README.md](../core/kvlend/README.md). |
| Training waits | `core/bubble/` → `libppb2.so` | Turns the waits of data-parallel and pipeline-parallel training jobs into windows. See [core/bubble/README.md](../core/bubble/README.md). |
| Clock lock | `core/clockd.py` | Optional, runs as root. It holds a card's GPU clock fixed while tests run on it (`paodd.py --lock-clocks MHZ`). |
| KernelBench support | `core/paod_kb.py`, `core/sitecustom/` | Lets KernelBench's timing function run inside windows without changing KernelBench. |
| Tools and tests | `core/tools/`, `validate/` | Status (`paod-stat`), a window tester (`paod-wintest`), a benchmark runner (`paod_bench.py`), a load generator, and the tests. See [core/tools/README.md](../core/tools/README.md). |

## Requirements

- Linux on x86-64 and an NVIDIA driver. No CUDA toolkit or headers are needed to build: the libraries reach the
  driver through its exported functions only.
- gcc, make, Python 3.8 or newer.
- For the forwarder: `aiohttp` (optionally `orjson` and `uvloop`).
- For tests written in Python: PyTorch with CUDA. For services: vLLM or SGLang.

## Build

```
make -C core          # libraries and programs in core/build/
```

## Quick start

On one card, by hand, with the static policy (windows of at most 20 ms, no forwarder):

```
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)
core/build/paod-arbiter --gpu $UUID --log /tmp/paod-win &
LD_PRELOAD=$PWD/core/build/libpaod_host.so vllm serve MODEL --port 8000 &
core/build/paod-wintest --gpu $UUID --n 100 --want-us 15000 --hold-us 14000 --period-us 100000
core/build/paod-stat $UUID --wlog 10
```

With the node daemon. Here window lengths follow the service's slack, and clients connect to the forwarder's
port 8000 instead of the engine's port 8001:

```
python3 core/paodd.py --gpu 0 --service 8000:8001:interactive:0 --clean-cpu 0=auto &
core/paod-run --host -- vllm serve MODEL --port 8001        # the service
core/paod-run --gpu 0 -- python my_benchmark.py             # a test
core/paod-run --status
core/paod-run --set-tier server                             # change the latency tier while everything runs
```

The two tiers use the MLPerf Inference limits for Llama-3.1-8B (p99 time to first token and time per output
token of 0.5 s and 30 ms, or 2 s and 100 ms). `--forwarder-arg=--tier-limits ...` sets others.

In a test, under the daemon's default policy, a script that times its trials with CUDA events needs no change.
Its GPU work runs in windows, and every reading can be checked afterwards (`paod.reading_flags`). The explicit
interface:

```python
import paod

with paod.Window(want_ms=30, min_ms=8) as w:       # blocks until the card is granted
    while w.remaining_ms() > trial_ms:
        run_one_trial()                            # synchronize before the trial ends
if w.clean:                                        # the whole window was exclusive
    keep_the_readings()

res = paod.run_trials(trial, n=100)                # windows planned for you; readings from unclean windows are redone
```

## Clients and ports

The forwarder has to see every request of a service: it is what tells the arbiter how long the service may be held.
`--service L:U:TIER:GPU` puts the forwarder on port L in front of the engine on port U. There are three ways to get
the clients' requests to it:

| | How | What changes | Root |
|---|---|---|---|
| Engine on an internal port | `--service 8000:8001:...`, engine started with `--host 127.0.0.1 --port 8001` | the engine's start command | no |
| Clients on a new port | `--service 8100:8000:...`, clients told to use 8100 | every client; clients left on 8000 are not protected | no |
| Redirect | `--service 8000:8000:...` | nothing | yes |

With the same port twice, the daemon gives the forwarder a free port of its own and adds kernel rules (iptables,
nat table, in a chain `PAOD-<daemon pid>` jumped to from PREROUTING and OUTPUT). Every new TCP connection to port
8000 on this host, from this host or from elsewhere, goes to the forwarder. The forwarder's own connections to the
engine come from 127.0.0.2 and are left alone. Connections to port 8000 on other hosts are not touched.

- While a forwarder is down, its rule is taken out, so clients reach the engine directly, unprotected, until the
  restarted forwarder listens again.
- The rules are removed when the daemon stops. A daemon killed without a chance to clean up leaves its rules behind,
  and clients would then be sent to a port nobody listens on. A new daemon removes such rules when it starts, and
  `paodd.py --clear-redirects` removes them at once. Under systemd, use `ExecStopPost=python3 core/paodd.py
  --clear-redirects`.
- Connections that were open before the rule existed keep going to the engine directly until the client reconnects.
  Start the daemon before the clients, or let them reconnect.
- IPv4 only. If the engine runs in a container with a published port, the redirect comes first and the container's
  own rules still apply to the forwarder's connection.
- The forwarder runs with the daemon's `--python`, which needs `aiohttp`.

## Policies

`paodd.py --policy` chooses a named set of rules. Flags given explicitly with `--arbiter-arg` and `--forwarder-arg`
still win. The rules in use are written to `<run-dir>/policy.json`.

| Policy | Rules |
|---|---|
| `standard` (default) | Forwarder: `--capacity-guard --net-gaps --backstop 0.97 --guard-window 120`. Arbiter: `--duty-headroom --max-window-us 60000 --kill-overrun-us 1000000`. Tests run with `PAOD_AUTO=1`. A test still on the GPU 1 s after its window ended is killed. Windows use 70 % of the published slack, and lending stops while the engine's KV-cache usage is high. |
| `minimal` | Every program's built-in defaults: 20 ms windows, no capacity rule, and the test's work outside timed trials is not put into windows. |
| `experimental` | Per-request latency accounting with credit windows for single trials longer than the slack (forwarder `--latency-bank`, arbiter `--credit-borrow --step-duty`), with the reserved core held only during windows. |

Other useful options:
- Arbiter `--kill-overrun-us N` (1 s in the standard and experimental policies): end a test still on the card N µs after its
  window was taken back. Without it, a kernel that does not end shares the GPU with the service until the test's time
  limit; next to vLLM the service then runs about three times slower per token. Tests that use a training job's waits
  get the same limit (`PAOD_KILL_OVERRUN_US`) and end themselves, since the training may run as another user.
- Arbiter `--catchup-after-us N` (default 100000): after a window that held the service longer than N µs, the
  next window waits until the service has caught up. Every request that arrived meanwhile must have its first
  token, and the service must have produced a token since the gate reopened. `0` turns this off.
- Daemon `--clean-cpu GPU=auto`: before picking a reserved core, the daemon times every core of the card's NUMA
  node, and skips a core more than 15 % slower than the median. `--no-core-check` turns the timing off;
  `--slow-cpus LIST` names cores never to pick.
- Arbiter `--no-foreign-check`: see the limitations below.
- Daemon `--lock-clocks MHZ`: needs `clockd.py`.
- Daemon `--kv-lend` and `--train-lend`: memory lending.
- Daemon `--bubble`: training waits.

All options are listed at the top of each program.

## What is guaranteed, and how

| Guarantee | Mechanism |
|---|---|
| After the acknowledgement, the card has no work of the resident job | A submitting thread registers before it checks the gate, and the keeper checks for registered threads after the gate is closed. Both sides use sequentially consistent atomics. |
| The resident job adds no work during a window | Every submitting call goes through the gate. The arbiter compares the job's submission counters at grant and at release; a difference marks the report. |
| The resident job is never held indefinitely | Every closing carries a hard limit, after which the job's threads release themselves. This also holds if the arbiter crashes or hangs. |
| A test that overruns does not hold the job | At the deadline the arbiter reopens the gate, and the window is reported as revoked. |
| A failing test does not take the job down | Tests and jobs are separate processes with their own driver contexts. A crash, an illegal address or running out of memory ends only the failing process. |
| A process that bypasses the gate is noticed | After every window, the driver's list of compute processes on the card is compared with the registered processes. An unknown process marks the window `PAOD_WF_FOREIGN`, and its readings are not clean. |
| Without an arbiter nothing happens | If a card has no gate block, the libraries pass every call through. |

## Tests

CPU-only tests (no GPU needed):

```
make -C core && core/build/t_auto_unit                 # automatic windowing and the window planner
bash core/kvlend/tools/mock/run_mock.sh                # memory lending on a mock driver
bash core/bubble/tests/mock/run_mock.sh /tmp/ppb2      # training waits on a mock NCCL
python3 core/tools/t_capacity.py                       # the forwarder's capacity rule
python3 core/tools/t_bank_credit.py                    # latency accounting and credit windows
python3 core/kvlend/tools/t_units_offline.py           # the adapters' chunk choices
```

On one idle GPU: `core/tools/t_smoke.sh CARD`, `core/tools/t_foreign.sh CARD`, `core/tools/t_faults.sh CARD RUNDIR`.
Tests with a real engine need a prepared environment. See [core/tools/README.md](../core/tools/README.md).

## Privileged setup (optional)

The daemon runs as an ordinary user and then serves only that user. Run as root, it serves every user and starts
each process under the caller's identity. Three settings need the administrator:

- **Card admission.** Restrict a card's device node (`/dev/nvidiaN`) to a group, and give that group with
  `--device-group`. Only processes started through the daemon can then open the card. Start `clockd.py` before
  restricting the node, because NVIDIA tools run as root reset device-node permissions.
- **Reserved cores.** Timing threads run on reserved CPU cores (`--clean-cpu`). To keep other processes off those
  cores, give them a cgroup v2 cpuset partition (Linux 6.7 or newer for remote partitions). The best layout is a
  threaded subtree, because then only the timing thread runs on the reserved core and the test's other threads
  (framework helpers, data loading) stay on the ordinary cores. In the commands below, `C` is the subtree and the
  reserved cores are 16 and 36:

  ```
  echo +cpuset > /sys/fs/cgroup/cgroup.subtree_control; mkdir C; echo +cpuset > C/cgroup.subtree_control
  cat /sys/fs/cgroup/cpuset.cpus.effective > C/cpuset.cpus; echo 16,36 > C/cpuset.cpus.exclusive
  mkdir C/prep C/reserved; echo threaded > C/prep/cgroup.type; echo threaded > C/reserved/cgroup.type
  echo 0-15,17-35,37-39 > C/prep/cpuset.cpus                     # must not overlap the reserved cores
  echo 16,36 > C/reserved/cpuset.cpus; echo 16,36 > C/reserved/cpuset.cpus.exclusive
  echo root > C/reserved/cpuset.cpus.partition                    # check that it reads "root", not "root invalid"
  chown USER C C/cgroup.procs C/cgroup.threads C/{prep,reserved} C/{prep,reserved}/cgroup.{procs,threads}
  echo DAEMON_PID > C/cgroup.procs                                # start the daemon inside the subtree
  ```

  Then run the daemon with `--reserved-cgroup C/reserved --prep-cgroup C/prep`: guests start in `prep`, and their
  timing thread alone moves into `reserved`. With a plain (domain) cgroup given as `--reserved-cgroup`, the whole
  test process moves there instead. Pinning the reserved cores to their base frequency makes CPU-bound trials
  independent of the machine's load.
- **Clock lock.** Start `sudo python3 core/clockd.py --user USER --gpu N`, then use `paodd.py --lock-clocks MHZ`.
- **Node-wide installation.** `/etc/ld.so.preload` lists `libpaod_host.so`, then `libpaod_kvlend.so` (memory lending)
  and `libppb2.so` (training waits) as needed. Services and training jobs then start as always, by anyone. Each library
  acts only where the daemon has set it up: the gate on the GPUs it manages (`--gpu`), memory lending on the GPUs of
  `--kv-lend` and `--train-lend`, training waits on the GPUs of `--bubble`. Everywhere else every call passes through.

## Limitations

- **A trial must fit into one window**, at most 60 ms under the standard policy. Longer trials need a larger
  `--max-window-us`; after each long window the service catches up before the next one (`--catchup-after-us`).
  Work that fits no window can run segmented (`PAOD_SEGMENT=1`), but a single kernel longer than a window cannot
  be cut.
- **Processes that bypass the gate are detected, not prevented.** The check runs once, right after each window.
  It misses a process that comes and goes within one window. It also counts a process that holds a context
  without running anything. Restrict the device nodes to prevent such processes. In a container with its own
  pid namespace, the driver's process ids are not the processes' own, so the check turns itself off after a few
  windows and logs this. `--no-foreign-check` turns it off from the start.
- **Clients must go through the forwarder.** Requests sent straight to the engine's port are not protected.
- **No windows next to a service until the forwarder has seen a few requests.** Before that it cannot estimate a
  safe hold. While it has seen fewer than 20 requests, its tail guards judge by the slowest one.
- **Trust model.** All users of a node are assumed to cooperate. The shared-memory files of a card are writable by
  the users of that card. A user who wants to interfere can do so, for example by writing those files or by
  holding a card outside the daemon.
- **CPU-bound trials.** Trials whose time depends on how fast the CPU launches kernels also depend on the reserved
  core's frequency. The daemon keeps that core awake while a test runs (`paod-awake`). Turbo still depends on how
  many other cores are busy, unless the cores are pinned to their base frequency.
- **Card state.** A card that has just served at full power runs hotter and boosts lower than an idle one. Each
  report includes the clock, power, temperature and clock-event reasons. Use `--lock-clocks` for absolute
  readings.
- **Memory.** Unless memory lending or pageable memory is used, a test must fit into the memory the job leaves
  free.
- **Multi-GPU services.** The workers of a service that spans cards share one gate, and they are stopped at the
  same point of their launch sequence. This assumes that they launch the same sequence, as tensor-parallel
  workers do. Unrelated services that share one gate need `--rendezvous off`.
