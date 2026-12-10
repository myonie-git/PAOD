"""KernelBench's CUDA-event timing, run inside PAOD windows. KernelBench itself is not changed.

    import paod_kb, kernelbench.timing
    paod_kb.install(kernelbench.timing)        # or let sitecustom/sitecustomize.py do it at import time

Two ways, chosen by the node daemon (PAOD_AUTOPATCH): "1" (install) replaces the function by a windowed version that
runs the trials itself; "wrap" (install_checked) keeps KernelBench's own function under automatic windowing
(PAOD_AUTO=1) and replaces, after the call, the readings that came from windows that were not clean.

After install(), kernelbench.timing.time_execution_with_cuda_event (what get_timing_function("cuda_event")
returns) keeps its signature and its per-trial procedure - synchronize, clear the L2 cache, record, run the
kernel, record, synchronize - but the trials run in exclusive windows of the card. If the card has no arbiter
the original function runs. Environment: PAOD_WANT_MS (window asked for, default 30), PAOD_SPIN_MS
(poll for a grant this long before sleeping, default 0), PAOD_KB_FALLBACK=1 (if the windows cannot be used,
time the plain way with a warning instead of raising).
"""
import os
import sys
import time

import paod

_orig = {}
last = {}                         # report of the most recent call: windows used, clock events, ...


def _windowed(mod):
    orig = mod.time_execution_with_cuda_event

    def time_execution_with_cuda_event(kernel_fn, args, num_warmup=3, num_trials=10, discard_first=1, verbose=True,
                                       device=None):
        import torch
        if device is None:
            device = torch.cuda.current_device()
        uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid)
        if paod.attach(uuid) != 0:                      # the card has no arbiter: nothing to do
            return orig(kernel_fn, args, num_warmup=num_warmup, num_trials=num_trials, discard_first=discard_first,
                        verbose=verbose, device=device)
        paod.set_wait_spin_ms(float(os.environ.get("PAOD_SPIN_MS", "0")))
        with torch.cuda.device(device):
            warm = []                              # wall time of each warm-up call
            for _ in range(num_warmup):
                t_w = time.perf_counter()
                kernel_fn(*args)
                torch.cuda.synchronize(device=device)
                warm.append(time.perf_counter() - t_w)
            torch.cuda.empty_cache()

            def trial():
                torch.cuda.synchronize(device=device)
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                mod.clear_l2_cache(device=device)
                start_event.record()
                _ = kernel_fn(*args)
                end_event.record()
                torch.cuda.synchronize(device=device)
                return start_event.elapsed_time(end_event)

            # size of the first window: the shortest of the last warm-up calls plus 1 ms for what a trial adds
            r = paod.run_trials(trial, num_trials, want_ms=float(os.environ.get("PAOD_WANT_MS", "30")),
                                   discard_first=discard_first, est_ms=(min(warm[-3:]) * 1e3 + 1.0) if warm else None)
        wins = r["windows"]
        last.clear()
        last.update(windows=len(wins), clean=sum(1 for w in wins if (w["flags"] & paod.WF_BREACH) == 0),
                    clock_events=sum(1 for w in wins if w["hw_reasons"]), err=r["err"], n=len(r["values"]),
                    paged=r.get("paged", 0))
        if r["err"]:
            msg = f"paod: {r['err']} ({len(r['values'])} of {num_trials} trials measured in windows)"
            if os.environ.get("PAOD_KB_FALLBACK") != "1":
                raise RuntimeError(msg)
            print(msg + "; timing the plain way, shared with the service", file=sys.stderr)
            return orig(kernel_fn, args, num_warmup=0, num_trials=num_trials, discard_first=discard_first,
                        verbose=verbose, device=device)
        if verbose:
            print(f"[paod] {num_trials} trials in {len(wins)} exclusive windows on {uuid}; "
                  f"clock events after {last['clock_events']} windows")
        return r["values"]

    return time_execution_with_cuda_event


def install(mod):
    """Replace mod.time_execution_with_cuda_event by the windowed version (once)."""
    if mod.__name__ in _orig:
        return
    _orig[mod.__name__] = mod.time_execution_with_cuda_event
    mod.time_execution_with_cuda_event = _windowed(mod)


def _checked(mod, max_rounds=5):
    """KernelBench's own timing function, kept as it is, under automatic windowing (PAOD_AUTO=1): after the call,
    the readings taken in windows that were not clean are replaced by readings of trials run again, so the list it
    returns holds only readings from clean windows, as with the windowed version above."""
    orig = mod.time_execution_with_cuda_event

    def time_execution_with_cuda_event(kernel_fn, args, num_warmup=3, num_trials=10, discard_first=1, verbose=True,
                                       device=None):
        m0 = paod.reading_mark()
        times = orig(kernel_fn, args, num_warmup=num_warmup, num_trials=num_trials, discard_first=discard_first,
                     verbose=verbose, device=device)
        m1 = paod.reading_mark()
        last.clear()
        if m0 is None or m1 is None:
            return times                           # a library without per-trial records
        paod.auto_settle()
        flags = paod.reading_flags(m0, m1 - m0)
        # one reading per trial run; the function returns the last num_trials of them (it drops discard_first)
        if len(flags) != len(times) + discard_first:
            last.update(checked=False, reason=f"{len(flags)} readings for {len(times)} times")
            return times
        bad = [i for i, f in enumerate(flags[discard_first:]) if f != 1]
        unknown = sum(1 for i in bad if flags[discard_first + i] != 0)
        n_bad, replaced, rounds = len(bad), 0, 0
        times = list(times)
        while bad and rounds < max_rounds:
            rounds += 1
            m0 = paod.reading_mark()
            more = orig(kernel_fn, args, num_warmup=0, num_trials=len(bad), discard_first=discard_first, verbose=False,
                        device=device)
            m1 = paod.reading_mark()
            paod.auto_settle()
            ff = paod.reading_flags(m0, m1 - m0)[discard_first:]
            good = [v for v, f in zip(more, ff) if f == 1]
            while bad and good:
                times[bad.pop(0)] = good.pop(0)
                replaced += 1
        last.update(checked=True, not_clean=n_bad, unknown=unknown, replaced=replaced, left=len(bad), rounds=rounds)
        if bad:
            print(f"paod: {len(bad)} of {num_trials} readings are from windows that were not clean and could not be "
                  f"replaced in {rounds} rounds", file=sys.stderr)
        return times

    return time_execution_with_cuda_event


def install_checked(mod):
    """Wrap mod.time_execution_with_cuda_event so that readings from windows that were not clean are replaced (once).
    For PAOD_AUTOPATCH=wrap: the harness keeps its own timing code, automatic windowing finds the trials."""
    if mod.__name__ in _orig:
        return
    _orig[mod.__name__] = mod.time_execution_with_cuda_event
    mod.time_execution_with_cuda_event = _checked(mod)
