"""Python binding of libpaod_guest.so (see paod.h).

    import paod
    with paod.Window(want_ms=18, min_ms=6) as w:      # blocks until the card is ours
        while w.remaining_ms() > need_ms:
            ... one timed trial; its GPU work must be finished (synchronized) before the deadline ...
    if w.clean:                                           # nobody else touched the card in the window
        keep the trials

The library is found through $PAOD_GUEST_LIB, else build/libpaod_guest.so next to this file. When the
process was started with that library in LD_PRELOAD, the same copy is used; it then also knows the
process's card from its CUDA context, so attach() needs no argument.
"""
import ctypes
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
UNMANAGED = 1
SRC_GATE, SRC_WAIT = 0, 1    # Grant.source
WF_REVOKED, WF_HOSTACT, WF_HOSTSET, WF_ACKERR = 1, 2, 4, 8
WF_CLOCKEVT = 0x100          # informative: the card reported a clock event after the window (report.hw_reasons)
WF_ARRIVAL = 0x200           # with WF_REVOKED: taken back early because the idle service got a request
WF_FOREIGN = 0x1000          # a process that did not come through the gate held a context on the card after the window
WF_BREACH = 0x3F | WF_FOREIGN  # any of these bits: the window was not exclusive
WF_PAGED = 0x400             # PAOD_PAGEABLE=1 only: the driver moved pageable memory of this process during the window
                             # (pages brought to the card or pushed off it, or page faults on the card). The window was
                             # exclusive, but times measured in it include that page handling.


class Grant(ctypes.Structure):
    _fields_ = [("win_seq", ctypes.c_uint64), ("request_mono_ns", ctypes.c_uint64), ("grant_mono_ns", ctypes.c_uint64),
                ("deadline_mono_ns", ctypes.c_uint64), ("length_ns", ctypes.c_uint64), ("hosts", ctypes.c_uint32),
                ("source", ctypes.c_uint32)]       # SRC_GATE: the arbiter closed the gate; SRC_WAIT: a wait of the training job


class Report(ctypes.Structure):
    _fields_ = [("win_seq", ctypes.c_uint64), ("flags", ctypes.c_uint32), ("hosts", ctypes.c_uint32),
                ("used_ns", ctypes.c_uint64), ("clock_mhz", ctypes.c_uint32), ("power_w", ctypes.c_uint32),
                ("temp_c", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("hw_reasons", ctypes.c_uint64)]


class Stats(ctypes.Structure):
    _fields_ = [(k, ctypes.c_uint64) for k in ("windows", "clean", "revoked", "not_granted", "submits_in_window",
                                               "submits_outside", "wait_ns_total", "held_ns_total")]


def _find():
    for p in (os.environ.get("PAOD_GUEST_LIB"), os.path.join(_HERE, "build", "libpaod_guest.so"),
              os.path.join(_HERE, "libpaod_guest.so")):
        if p and os.path.exists(p):
            return p
    raise OSError("libpaod_guest.so not found; set PAOD_GUEST_LIB")


lib = ctypes.CDLL(_find())
lib.paod_attach.argtypes = [ctypes.c_char_p]
lib.paod_window_begin.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64, ctypes.POINTER(Grant)]
lib.paod_window_end.argtypes = [ctypes.POINTER(Report)]
lib.paod_set_wait_spin_ns.argtypes = [ctypes.c_uint64]
lib.paod_set_wait_spin_ns.restype = None
lib.paod_now_ns.restype = ctypes.c_uint64
lib.paod_get_stats.argtypes = [ctypes.POINTER(Stats)]
lib.paod_get_stats.restype = None
lib.paod_gpu.restype = ctypes.c_char_p
try:                                      # segmented mode (libraries built before it do not have these)
    lib.paod_paused_ns.restype = ctypes.c_uint64
    lib.paod_segment_info.argtypes = [ctypes.POINTER(ctypes.c_uint64 * 8)]
    lib.paod_segment_info.restype = None
    _HAS_SEGMENT = True
except AttributeError:
    _HAS_SEGMENT = False
try:
    lib.paod_max_window_ns.restype = ctypes.c_uint64
    _HAS_MAXWIN = True
except AttributeError:               # a library built before this call existed
    _HAS_MAXWIN = False
try:
    lib.paod_window_remaining_ns.restype = ctypes.c_uint64
    _HAS_REMAINING = True
except AttributeError:
    _HAS_REMAINING = False

now_ns = lib.paod_now_ns


def attach(uuid=None):
    """0 = attached, UNMANAGED = the card has no gate block, <0 = -errno."""
    return lib.paod_attach(uuid.encode() if uuid else None)


def run_ab(trial_a, trial_b, n, **kw):
    """Compare two candidates: run `trial_a()` and `trial_b()` in alternation, n pairs, both trials of a pair in the
    same window right after each other (the order flips from pair to pair). Takes the arguments of run_trials.

    What tuning needs is which candidate is faster and by how much, not two absolute times. The state of the card
    (clock, power, temperature) drifts with what the service and earlier windows did, and shifts a reading by
    percents; two candidates measured one after the other see different states. Measured as pairs they see the same
    state, and the drift cancels in the ratio.

    Returns run_trials' dictionary with "values" = list of (a, b) and in addition "a_ms", "b_ms" (medians) and
    "ratio" = median over the pairs of b / a, "ratio_p10", "ratio_p90".
    """
    flip = [0]

    def pair():
        flip[0] ^= 1
        if flip[0]:
            a = trial_a()
            b = trial_b()
        else:
            b = trial_b()
            a = trial_a()
        return (a, b)

    r = run_trials(pair, n, **kw)
    v = r["values"]
    if v:
        q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
        ra = [b / a for a, b in v if a > 0]
        r.update(a_ms=q([a for a, _ in v], .5), b_ms=q([b for _, b in v], .5), ratio=q(ra, .5), ratio_p10=q(ra, .1),
                 ratio_p90=q(ra, .9))
    return r


def paused_ms():
    """Segmented mode (PAOD_SEGMENT=1): total time this process has waited for windows, in ms. A section
    timed with a wall clock took its wall time minus the growth of this value."""
    return lib.paod_paused_ns() / 1e6 if _HAS_SEGMENT else 0.0


def segment_info():
    """Segmented mode: {"on", "windows", "bad_windows", "chunks", "per_chunk", "chunk_ms"}."""
    if not _HAS_SEGMENT:
        return {"on": False}
    a = (ctypes.c_uint64 * 8)()
    lib.paod_segment_info(ctypes.byref(a))
    return {"on": bool(a[5]), "windows": a[0], "bad_windows": a[1], "chunks": a[2], "per_chunk": a[3],
            "chunk_ms": a[4] / 1e6, "given_back_idle": a[6], "paged_windows": a[7]}


def auto_info():
    """Automatic whole-trial CUevent windowing (PAOD_AUTO=1):
    {"on", "armed", "trials", "trial_est_ms", "live_timing_events", "proactive_releases",
     "timed_windows", "timed_bad_windows"}."""
    try:
        f = lib.paod_auto_info
    except AttributeError:
        return {"on": False, "armed": False, "trials": 0, "trial_est_ms": 0.0}
    a = (ctypes.c_uint64 * 8)()
    f(ctypes.byref(a))
    return {"on": bool(a[0]), "armed": bool(a[1]), "trials": a[2], "trial_est_ms": a[3] / 1e6,
            "live_timing_events": a[4], "proactive_releases": a[5],
            "timed_windows": a[6], "timed_bad_windows": a[7]}


def trial_counts():
    """Per-trial records of automatic windowing (PAOD_AUTO=1): {"trials", "final", "clean", "unclean", "split",
    "readings", "unclean_readings", "waiting"} ("final": trials whose window has reported; "split": ran across two
    windows; "waiting": trials whose window has not been given back yet)."""
    try:
        f = lib.paod_trial_counts
    except AttributeError:
        return {}
    a = (ctypes.c_uint64 * 8)()
    f(ctypes.byref(a))
    keys = ("trials", "final", "clean", "unclean", "split", "readings", "unclean_readings", "waiting")
    return dict(zip(keys, list(a)))


def reading_mark():
    """Number of readings (cuEventElapsedTime on two timing events) the process has taken so far; with reading_flags,
    the readings a call made are the ones between two marks."""
    try:
        f = lib.paod_reading_mark
    except AttributeError:
        return None
    f.restype = ctypes.c_uint64
    return f()


def reading_flags(start, n):
    """For readings start .. start+n-1: 1 = taken on a trial that ran in a clean window, 0 = it did not, -1 = not known
    (its window has not reported, or the two events were not a trial found), -2 = too old or not taken."""
    if n <= 0:
        return []
    f = lib.paod_reading_flags
    f.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int8)]
    out = (ctypes.c_int8 * n)()
    f(start, n, out)
    return list(out)


def auto_settle():
    """Give back the automatic window held now (when no trial is open), so that its trials get their verdict at once
    instead of after the idle time. True if a window was given back."""
    try:
        return bool(lib.paod_auto_settle())
    except AttributeError:
        return False


def pageable_info():
    """PAOD_PAGEABLE=1: {"allocations", "bytes"} answered with pageable memory so far (zeros: the mode is off)."""
    try:
        f = lib.paod_pageable_info
    except AttributeError:
        return {"allocations": 0, "bytes": 0}
    a = (ctypes.c_uint64 * 2)()
    f(ctypes.byref(a))
    return {"allocations": a[0], "bytes": a[1]}


def paging_info():
    """PAOD_PAGEABLE=1: what the driver's own counters say about this process's pageable memory.
    {"available": the counters could be set up (False: windows are not checked and everything else is 0),
     "windows": windows checked, "paged_windows": windows in which pages moved (reported with WF_PAGED),
     "in_mb_windows" / "out_mb_windows" / "faults_windows": MiB brought host -> card, MiB pushed card -> host and page
     faults on the card inside windows, "in_mb" / "out_mb": the same two since the first pageable allocation, inside and
     outside windows, "mode": "off", "fit" (PAOD_PAGEABLE=1: an allocation that does not fit the card is refused) or
     "over" (PAOD_PAGEABLE=over: it pages instead), "refused": allocations refused, "reserve_mb": kept for the
     service}."""
    try:
        f = lib.paod_paging_info
    except AttributeError:               # a library built before this call existed
        return {"available": False, "windows": 0, "paged_windows": 0}
    a = (ctypes.c_uint64 * 12)()
    f(ctypes.byref(a))
    mb = 1 << 20
    return {"available": bool(a[0]), "windows": a[1], "paged_windows": a[2], "in_mb_windows": round(a[3] / mb, 2),
            "out_mb_windows": round(a[4] / mb, 2), "faults_windows": a[5], "in_mb": round(a[6] / mb, 2),
            "out_mb": round(a[7] / mb, 2), "mode": ("off", "fit", "over")[min(a[8], 2)], "refused": a[9],
            "reserve_mb": round(a[10] / mb), "held_mb": round(a[11] / mb)}


def vram_info():
    """Multi-agent VRAM admission ledger (PAOD_VRAM_ADMIT=1 / PAOD_VRAM_NEED_MB):
    {"on", "admitted", "wait_ms", "need_mb", "reserve_mb", "peers_at_entry"}."""
    try:
        f = lib.paod_vram_info
    except AttributeError:
        return {"on": False, "admitted": False, "wait_ms": 0.0}
    a = (ctypes.c_uint64 * 6)()
    f(ctypes.byref(a))
    mb = 1 << 20
    return {"on": bool(a[0]), "admitted": bool(a[1]), "wait_ms": round(a[2] / 1e6, 2),
            "need_mb": round(a[3] / mb), "reserve_mb": round(a[4] / mb), "peers_at_entry": a[5]}


def bubble_info():
    """Windows taken from the waits of a training job on this card (the daemon's --bubble; paod.h):
    {"on": waits are taken on this card, "windows": windows that were waits, "revoked": of them, taken back by the job
    while this process was on the card, "host_activity": of them, a host submitted during the window, "fallbacks":
    requests that went to the arbiter because no wait came, "held_ms", "wait_ms": time spent looking for the waits that
    were taken, "slot": place of this card among the job's cards}. Grant.source says for each window which kind it was."""
    try:
        f = lib.paod_bubble_info
    except AttributeError:               # a library built before these windows existed
        return {"on": False, "windows": 0, "fallbacks": 0}
    a = (ctypes.c_uint64 * 8)()
    f(ctypes.byref(a))
    return {"on": bool(a[0]), "windows": a[1], "revoked": a[2], "host_activity": a[3], "fallbacks": a[4],
            "held_ms": round(a[5] / 1e6, 3), "wait_ms": round(a[6] / 1e6, 3), "slot": a[7]}


def set_wait_spin_ms(ms):
    lib.paod_set_wait_spin_ns(int(ms * 1e6))


def stats():
    s = Stats()
    lib.paod_get_stats(ctypes.byref(s))
    return {k: getattr(s, k) for k, _ in Stats._fields_}


def gpu():
    return lib.paod_gpu().decode()


_libc = None


def core_mhz():
    """Frequency (MHz) the CPU this thread is on has just been running at, or None. Linux reports it from the
    APERF/MPERF counters over the last scheduler tick, so read right after a window it is the frequency the
    window's trials ran at. A timing thread that is only awake in windows can be left at the lowest frequency by
    the governor: this is how to see it."""
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL(None)
        with open(f"/sys/devices/system/cpu/cpu{_libc.sched_getcpu()}/cpufreq/scaling_cur_freq") as fh:
            return int(fh.read()) / 1000.0
    except (OSError, ValueError, AttributeError):
        return None


def max_window_ms():
    """Longest window the arbiter of this card grants (None if unknown or not attached)."""
    v = lib.paod_max_window_ns() if _HAS_MAXWIN else 0
    return v / 1e6 if v else None


class Window:
    """One exclusive window. rc: 0 granted, UNMANAGED (no arbiter: nothing reserved), <0 not granted."""

    def __init__(self, want_ms, min_ms=0.0, timeout_s=None):
        self.want_ns, self.min_ns = int(want_ms * 1e6), int(min_ms * 1e6)
        self.timeout_ns = -1 if timeout_s is None else int(timeout_s * 1e9)
        self.grant, self.report, self.rc, self.end_rc = Grant(), Report(), None, None

    def begin(self):
        self.rc = lib.paod_window_begin(self.want_ns, self.min_ns, self.timeout_ns, ctypes.byref(self.grant))
        return self.rc

    def end(self):
        if self.rc == 0 and self.end_rc is None:
            self.end_rc = lib.paod_window_end(ctypes.byref(self.report))
        return self.end_rc

    def __enter__(self):
        self.begin()
        return self

    def __exit__(self, *exc):
        self.end()
        return False

    @property
    def granted(self):
        return self.rc == 0

    @property
    def clean(self):
        """True if what was measured in the window can be kept: it was granted, nobody else touched the card in it,
        and the driver did not have to move pageable memory of this process during it (see `paged`)."""
        return self.rc == 0 and self.end_rc == 0 and (self.report.flags & (WF_BREACH | WF_PAGED)) == 0

    @property
    def paged(self):
        """PAOD_PAGEABLE=1: True if pages of this process were brought to the card or pushed off it during the
        window. The times measured in it include the driver's page handling; the pages a trial touched are on the card
        afterwards, so measuring again normally gives a window without it."""
        return self.rc == 0 and self.end_rc == 0 and bool(self.report.flags & WF_PAGED)

    @property
    def clock_event(self):
        """Clock event reasons the card reported right after the window (0 = none, 0x4 = power cap)."""
        return self.report.hw_reasons if self.rc == 0 and self.end_rc == 0 else 0

    def remaining_ms(self):
        """Time left in the window (ms). It can drop to zero before the deadline given at the grant: the arbiter
        takes the card back early when the service was idle at the grant and a request arrives."""
        if self.rc != 0:
            return float("inf")
        if _HAS_REMAINING:
            return lib.paod_window_remaining_ns() / 1e6
        return (self.grant.deadline_mono_ns - now_ns()) / 1e6


def run_trials(trial, n, want_ms=30.0, min_ms=0.0, safety=1.25, timeout_s=600.0, discard_first=0, pad_ms=0.5,
               prime_outside=True, first_wait_s=2.0, est_ms=None, paged_limit=6):
    """Run `trial()` n times inside exclusive windows and return {"values", "windows", "est_ms", "err",
    "not_granted", "primed", "empty", "first_ms", "relaxed", "hint_ms", "paged"} ("windows": one record per window, with
    "source" SRC_GATE or SRC_WAIT, a wait of the training job on the card; "first_ms": wall time of the first
    trial the process ran; "relaxed": how often the size asked for the first trial was reduced while
    waiting; "hint_ms": the `est_ms` it was given).

    `trial` runs one complete timed trial (its GPU work finished when it returns) and returns the
    measurement. A trial is started only if the rest of the window covers the longest of the last 16
    trials (wall time, times `safety`, plus 0.3 ms); trials of a window whose report shows a breach are
    dropped and repeated. "err" is set, and fewer than n values returned, if one trial does not fit the
    longest window the arbiter grants, if no window is granted, or after `timeout_s`.

    The first `discard_first` trials are run and dropped. They carry the one-time costs of a process
    (memory allocation after an empty_cache, lazy initialisation) and can take several times as long as the
    rest: put into a window they overrun it. With `prime_outside` (the default) they are therefore run
    before the first window is asked for, as part of the preparation, sharing the card like any warm-up.
    With `prime_outside=False` they are run in windows and dropped there.

    How long a trial takes is only known from trials that ran in clean windows. Until there is one, the
    only figure is a stand-in. The best one is `est_ms`: what the caller measured for one trial in steady
    state before calling, for example the shortest of its last warm-up calls plus the fixed steps of a trial.
    It was measured while sharing the card, so it can be too long, by the slowdown from sharing; it carries
    no one-time costs. With it the first request asks for what that figure needs, waits `first_wait_s`, and
    then asks for less, halving each time, but never less than a third of it. Without `est_ms` the stand-in
    is the wall time of a primed trial, which includes one-time costs and was seen 2 to 22 times too long:
    then the first request asks for at least the smaller of "what the stand-in would need" and `want_ms`,
    and relaxing has no lower limit. In both cases the reason is the same: when the service has little
    slack a long window may never come, and a trial that needs a short one must not starve because of an
    inflated estimate. If the trial overruns the window it got, the next request asks for a longer one than
    that (1.3 times, never relaxed below it), again starting from the safe size and coming down.

    Three more things keep one slow or unlucky trial from blocking everything. At the start of a window one
    trial is started even when the longest recent trial would not fit, as long as the median one does. Every
    request asks for `pad_ms` more than the trial needs: the thread needs a moment after the grant, and a
    window of exactly the needed length would always be found a hair too short. And a window that turns out
    too short is given back unused and the request repeated until `timeout_s`. The measurement gives up early
    only when a trial measured in clean windows, plus the pad, is longer than the longest window the arbiter
    grants, or when a trial has overrun three windows of that longest length in a row.

    Pageable memory (PAOD_PAGEABLE=1). A window in which the driver had to move pages of this process (WF_PAGED:
    pages the driver had pushed to host memory to make room for the service, or pages touched for the first time) is
    treated like a breach: its trials are dropped. They have brought what a trial touches back to the card, so the
    next window is normally free of it. "paged" counts those windows. If it happens `paged_limit` times in a row, what
    one trial uses does not stay on the card next to the service, and "err" says so instead of returning times with
    paging in them.
    """
    import time
    values, wins = [], []
    skip = int(discard_first)
    out = {"values": values, "windows": wins, "est_ms": None, "err": None, "primed": 0, "empty": 0, "first_ms": None,
           "relaxed": 0, "hint_ms": None, "paged": 0}
    t_stop = time.monotonic() + timeout_s
    max_win = max_window_ms()
    # the sizing rules (estimate, what to ask for, whether one more trial fits) are in pd_plan.h, shared with
    # automatic windowing; this loop runs the trials and keeps the values
    h = _plan_new(want_ms, min_ms, safety, pad_ms, first_wait_s, paged_limit, max_win or 0.0)
    if h < 0:
        out["err"] = "no planner free in the library"
        return out
    try:
        primed = 0
        if prime_outside:
            while skip > 0:
                t0 = now_ns()
                trial()
                _plan_prime(h, (now_ns() - t0) / 1e6)      # includes the one-time costs and any sharing
                skip -= 1
                primed += 1
            out["primed"] = primed
        if est_ms is not None and est_ms > 0:              # steady-state figure from the caller
            _plan_hint(h, float(est_ms))
            out["hint_ms"] = float(est_ms)
        req = (ctypes.c_double * 3)()
        while len(values) < n:
            if time.monotonic() > t_stop:
                out["err"] = "time limit"
                break
            if _plan_request(h, req) != 0:
                out["err"] = _plan_message(h)
                break
            ask, floor, tmo = req[0], req[1], req[2]
            w = Window(ask, floor, timeout_s=tmo)
            if w.begin() != 0:
                if _plan_not_granted(h, w.rc) < 0:
                    out["err"] = _plan_message(h)
                    break
                continue
            got = []
            k = 0
            while _plan_may_start(h, w.remaining_ms()):
                t0 = now_ns()
                v = trial()
                _plan_trial(h, (now_ns() - t0) / 1e6)
                got.append(v)
                k += 1
                if len(values) + len(got) - skip >= n:
                    break
            cpu_mhz = core_mhz() if k else None      # before giving the window back: nothing else has run on this core since
            w.end()
            length = w.grant.length_ns / 1e6
            wins.append({"seq": w.grant.win_seq, "len_ms": length, "trials": k, "flags": w.report.flags,
                         "source": int(w.grant.source), "used_ms": w.report.used_ns / 1e6,
                         "clock_mhz": w.report.clock_mhz, "power_w": w.report.power_w, "temp_c": w.report.temp_c,
                         "hw_reasons": w.report.hw_reasons, "core_mhz": cpu_mhz,
                         "wait_ms": (w.grant.grant_mono_ns - w.grant.request_mono_ns) / 1e6})
            if _plan_window_done(h, w.report.flags if w.end_rc == 0 else 0, length, int(w.end_rc == 0)):
                drop = min(skip, len(got))
                skip -= drop
                values.extend(got[drop:])
            info = _plan_info(h)
            if info[2]:
                out["err"] = _plan_message(h)
                break
            if info[1] > 0:
                time.sleep(info[1])
        del values[n:]
        info = _plan_info(h)
        out["est_ms"] = info[0] if info[0] > 0 else None
        out["first_ms"] = info[10] if info[10] >= 0 else None
        out["not_granted"] = int(info[5])
        out["empty"] = int(info[6])
        out["relaxed"] = int(info[7])
        out["cut_short"] = int(info[8])
        out["paged"] = int(info[9])
    finally:
        _plan_free(h)
    return out


def _plan_new(want_ms, min_ms, safety, pad_ms, first_wait_s, paged_limit, max_win_ms):
    f = lib.paod_plan_new
    f.argtypes = [ctypes.c_double] * 5 + [ctypes.c_int, ctypes.c_double]
    f.restype = ctypes.c_int
    return f(float(want_ms), float(min_ms), float(safety), float(pad_ms), float(first_wait_s), int(paged_limit),
             float(max_win_ms))


def _plan_call(name, h, *args, argtypes=(), restype=ctypes.c_int):
    f = getattr(lib, name)
    f.argtypes = [ctypes.c_int] + list(argtypes)
    f.restype = restype
    return f(h, *args)


def _plan_free(h):
    _plan_call("paod_plan_free", h, restype=None)


def _plan_prime(h, wall_ms):
    _plan_call("paod_plan_prime", h, float(wall_ms), argtypes=[ctypes.c_double], restype=None)


def _plan_hint(h, est_ms):
    _plan_call("paod_plan_hint", h, float(est_ms), argtypes=[ctypes.c_double], restype=None)


def _plan_request(h, out3):
    return _plan_call("paod_plan_request", h, out3, argtypes=[ctypes.POINTER(ctypes.c_double * 3)])


def _plan_not_granted(h, rc):
    return _plan_call("paod_plan_not_granted", h, int(rc), argtypes=[ctypes.c_int])


def _plan_may_start(h, rem_ms):
    return _plan_call("paod_plan_may_start", h, float(rem_ms), argtypes=[ctypes.c_double])


def _plan_trial(h, wall_ms):
    _plan_call("paod_plan_trial", h, float(wall_ms), argtypes=[ctypes.c_double], restype=None)


def _plan_window_done(h, flags, length_ms, end_ok):
    return _plan_call("paod_plan_window_done", h, int(flags), float(length_ms), int(end_ok),
                      argtypes=[ctypes.c_uint32, ctypes.c_double, ctypes.c_int])


def _plan_info(h):
    out = (ctypes.c_double * 16)()
    _plan_call("paod_plan_info", h, out, argtypes=[ctypes.POINTER(ctypes.c_double * 16)], restype=None)
    return list(out)


def _plan_message(h):
    """The planner's reason for giving up, in the words run_trials always used."""
    i = _plan_info(h)
    err, a, b = int(i[2]), i[3], i[4]
    if err == -1:
        return f"one trial needs about {a:.1f} ms alone on the card; the longest window the arbiter grants is {b:.1f} ms"
    if err == -2:
        return f"no window (rc {int(a)})"
    if err == -3:
        return (f"pageable memory of this process was moved in {int(a)} windows in a row: what one trial uses does not "
                "stay on the card next to the service")
    if err == -4:
        return (f"one trial does not finish inside the longest window the arbiter grants ({a:.1f} ms); "
                f"it ran {b:.1f} ms sharing the card")
    if err == -5:
        return f"one trial needs about {a:.1f} ms alone on the card; the longest window granted was {b:.1f} ms"
    return f"planner error {err}"
