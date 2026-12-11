<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="PAOD" src="assets/logo-light.svg" width="46%">
  </picture>
</p>

<h3 align="center">Burst tests run alone on shared GPUs, while inference and training stay on target</h3>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Linux%20%7C%20NVIDIA%20GPUs-76B900">
  <img alt="Engines" src="https://img.shields.io/badge/Engines-vLLM%20%7C%20SGLang-blueviolet">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.8%2B-3776AB">
</p>

<p align="center">
  <a href="docs/guide.md"><b>Guide</b></a> |
  <a href="#quick-start"><b>Quick start</b></a> |
  <a href="core/kvlend/README.md"><b>Memory lending</b></a> |
  <a href="core/bubble/README.md"><b>Training waits</b></a> |
  <a href="core/tools/README.md"><b>Tests</b></a>
</p>

---

PAOD lets burst tests, short GPU jobs such as kernel benchmarks, autotuning trials and smoke tests, share GPUs with
LLM services, training jobs and each other. A test gets the whole GPU while it runs, so its readings are as if it
had the GPU to itself. The jobs it shares with are not hurt: a service keeps meeting its latency targets, and a
training job's steps barely slow down. Neither the jobs nor the tests need code changes.

- **Exclusive windows**: PAOD pauses the long-running job at the point where its GPU work has drained, and gives the whole
  GPU to a test for a few milliseconds.
- **Long-running jobs keep their targets**: each window is only as long as the job can spare. For a service, that is the
  slack left before any in-flight request would miss its p99 latency limit, and lending stops while the service's
  tail latency or KV-cache use is close to its limits. For a training job, it is the time its ranks wait anyway.
- **Contained tests**: tests can borrow memory the job is not using, and give it back at once. If a window was not
  exclusive, its readings are flagged so that they can be measured again.

<p align="center"><img alt="How a window happens" src="assets/window.svg" width="92%"></p>

## Quick start

Root installs PAOD once for the whole node; services and training jobs then start as always, by anyone:

```
make -C core                                                          # needs only gcc
echo "$PWD/core/build/libpaod_host.so" >> /etc/ld.so.preload           # as root: every process gets the gate
python3 core/paodd.py --gpu 0 --service 8000:8000:interactive:0 --clean-cpu 0=auto &   # as root

vllm serve MODEL --port 8000                                          # unchanged; clients keep using port 8000
core/paod-run --gpu 0 -- python my_benchmark.py                       # a burst test, queued for card 0
core/paod-run --status
```

Giving the service's port twice (`8000:8000`) makes the daemon redirect new connections to that port through its
forwarder, so neither the service nor its clients change. Without root, see the [guide](docs/guide.md).

Tests that time their trials with CUDA events need no change. To ask for windows explicitly:

```python
import paod

with paod.Window(want_ms=30) as w:
    while w.remaining_ms() > trial_ms:
        run_one_trial()
print(w.clean)          # True if the whole window was exclusive
```

## Learn more

- [Guide](docs/guide.md): how a window happens, the components, policies, guarantees, privileged setup, limitations
- [Memory lending](core/kvlend/README.md): lending a service's free KV cache, or a training job's cached memory
- [Training waits](core/bubble/README.md): turning the waits of data- and pipeline-parallel jobs into windows
- [Tools and tests](core/tools/README.md): the tests, from CPU-only to a real engine
- [Forwarder design](DESIGN.md): how the service's slack is tracked and published

PAOD is a research prototype. It has run with NVIDIA drivers 535 to 580, vLLM 0.34 and SGLang 0.5, on RTX 2080 Ti
to H200 GPUs.

## License

Apache License 2.0. See [LICENSE](LICENSE).
