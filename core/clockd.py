#!/usr/bin/env python3
"""clockd: holds a card's GPU clock at one frequency while a measurement runs on it (the root part of --lock-clocks).

Why: a card that has just served at full load is hotter than an idle one and boosts lower for a while; a test run in a
window right after the service stops reads 3-7 % slower on matrix-multiply operators (measured on an RTX 4090). Held at a
frequency the card sustains hot (2160 MHz on an RTX 4090), the reading no longer depends on what ran before. Setting
the clock needs root. clockd is the only part of the system that runs as root for it, and it does nothing else.

    clockd.py --user NAME --gpu INDEX|UUID [--gpu ...] [--sock /run/paod-clockd.sock] [--mhz-range 1000-2600]
              [--max-hours 24] [--log PATH]
    clockd.py ctl status|shutdown [--sock PATH]          (as NAME: ask a running clockd)
    clockd.py ctl hold GPU MHZ SECONDS [--sock PATH]     (as NAME: hold a card for a while, for tests)

Requests are JSON lines on a UNIX socket that only NAME and root can open:
  {"op": "lock", "gpu": UUID|INDEX, "mhz": M}   hold the card at M MHz (lowest = highest = M) for as long as this
                                                connection stays open or until "unlock". Refused when the card is not
                                                one of --gpu, M is outside --mhz-range, another connection holds the
                                                card at another frequency, or a compute process of another account
                                                is on the card.
  {"op": "unlock"}                              release this connection's cards; the answer says how long each was held
                                                and whether it was given up early (see below)
  {"op": "status"}                              cards, holders, SM clocks now
  {"op": "shutdown"}                            release everything and exit
A lock lives no longer than the connection that asked for it, so a client that dies cannot leave a card locked. While
a card is held, clockd looks at its compute processes every second: if one belongs to another account, the card is
released at once (that account gets the card's normal clocks back) and the holder is told at "unlock". On exit
(shutdown, SIGTERM, SIGINT, SIGHUP, --max-hours) every held card is released.

clockd keeps the NVIDIA management library open while it runs. Two consequences: without persistence mode a card keeps
its lock even when no other process has it open (clockd is such a process), and clockd opens the device files only
once, at start. Root NVIDIA tools put device files back to their default mode when they open them, so start clockd
before restricting device files to a group (paodd --device-group), not after.
"""
import argparse
import ctypes
import json
import os
import pwd
import signal
import socket
import struct
import sys
import threading
import time

SOCK = "/run/paod-clockd.sock"
NVML_CLOCK_SM = 1
NVML_ERROR_INSUFFICIENT_SIZE = 7


class NvmlError(RuntimeError):
    pass


class ProcInfo(ctypes.Structure):          # nvmlProcessInfo_t (v2 layout), used by ..._v3
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


class Nvml:
    """The few NVML calls clockd needs, through ctypes (no Python package needed in root's interpreter)."""

    def __init__(self, dry_run=False):
        self.dry_run = dry_run                  # test the protocol without touching clocks (no root needed)
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = ctypes.c_char_p
        self.ok(self.lib.nvmlInit_v2())

    def ok(self, rc):
        if rc != 0:
            raise NvmlError(f"NVML error {rc}: {self.lib.nvmlErrorString(rc).decode()}")

    def count(self):
        n = ctypes.c_uint()
        self.ok(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)))
        return n.value

    def handle(self, index):
        h = ctypes.c_void_p()
        self.ok(self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(h)))
        return h

    def uuid(self, h):
        buf = ctypes.create_string_buffer(96)
        self.ok(self.lib.nvmlDeviceGetUUID(h, buf, ctypes.c_uint(96)))
        return buf.value.decode()

    def sm_clock(self, h):
        v = ctypes.c_uint()
        self.ok(self.lib.nvmlDeviceGetClockInfo(h, ctypes.c_int(NVML_CLOCK_SM), ctypes.byref(v)))
        return v.value

    def lock(self, h, mhz):
        if not self.dry_run:
            self.ok(self.lib.nvmlDeviceSetGpuLockedClocks(h, ctypes.c_uint(mhz), ctypes.c_uint(mhz)))

    def reset(self, h):
        if not self.dry_run:
            self.ok(self.lib.nvmlDeviceResetGpuLockedClocks(h))

    def pids(self, h):
        n = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(n), None)
        if rc == 0:
            return []
        if rc != NVML_ERROR_INSUFFICIENT_SIZE:
            self.ok(rc)
        for _ in range(3):
            n = ctypes.c_uint(n.value + 8)
            arr = (ProcInfo * n.value)()
            rc = self.lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(n), arr)
            if rc == 0:
                return [arr[i].pid for i in range(n.value)]
            if rc != NVML_ERROR_INSUFFICIENT_SIZE:
                self.ok(rc)
        raise NvmlError("process list keeps growing")


def owner(pid):
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None                         # gone since NVML listed it


class Clockd:
    def __init__(self, a):
        self.a = a
        pw = pwd.getpwnam(a.user)
        self.uid, self.gid = pw.pw_uid, pw.pw_gid
        lo, hi = a.mhz_range.split("-")
        self.lo, self.hi = int(lo), int(hi)
        self.logf = None
        if a.log:
            fd = os.open(a.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
            if os.geteuid() == 0:
                os.fchown(fd, self.uid, self.gid)
            self.logf = os.fdopen(fd, "a")
        self.nvml = Nvml(a.dry_run)
        by_uuid = {}
        for i in range(self.nvml.count()):
            h = self.nvml.handle(i)
            by_uuid[self.nvml.uuid(h)] = (i, h)
        self.cards = {}                     # uuid -> {"index", "h", "mhz", "holders", "since"}
        for g in a.gpu:
            hit = [u for u, (i, _) in by_uuid.items() if g == u or g == str(i)]
            if not hit:
                sys.exit(f"clockd: no card {g}")
            i, h = by_uuid[hit[0]]
            self.cards[hit[0]] = {"index": i, "h": h, "mhz": None, "holders": set(), "since": None}
        self.mu = threading.Lock()
        self.conns = {}                     # connection id -> {"cards": set of uuids, "notes": {uuid: note}}
        self.seq = 0
        self.stop = threading.Event()
        self.t_start = time.time()

    def log(self, msg, **kw):
        line = json.dumps(dict({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "msg": msg}, **kw))
        print(line, flush=True)
        if self.logf:
            self.logf.write(line + "\n")
            self.logf.flush()

    def find(self, g):
        g = str(g)
        for u, c in self.cards.items():
            if g == u or g == str(c["index"]):
                return u, c
        return None, None

    def foreign(self, c):
        """Compute processes on the card that belong to neither NAME nor anyone NVML lists without an owner."""
        out = []
        for pid in self.nvml.pids(c["h"]):
            uid = owner(pid)
            if uid is not None and uid != self.uid:
                out.append({"pid": pid, "uid": uid})
        return out

    # --- requests
    def lock(self, cid, gpu, mhz):
        u, c = self.find(gpu)
        if c is None:
            return {"ok": False, "err": f"card {gpu} is not one of this clockd's cards"}
        if not isinstance(mhz, int) or not self.lo <= mhz <= self.hi:
            return {"ok": False, "err": f"{mhz} MHz is outside {self.lo}-{self.hi}"}
        t0 = time.time()
        with self.mu:
            if c["mhz"] is not None and c["mhz"] != mhz:
                return {"ok": False, "err": f"card {c['index']} is held at {c['mhz']} MHz by another connection"}
            fx = self.foreign(c)
            if fx:
                return {"ok": False, "err": f"card {c['index']} has compute processes of another account: {fx}"}
            if c["mhz"] is None:
                self.nvml.lock(c["h"], mhz)
                c.update(mhz=mhz, since=time.time())
                self.log("locked", gpu=c["index"], mhz=mhz, conn=cid)
            c["holders"].add(cid)
            self.conns[cid]["cards"].add(u)
        return {"ok": True, "gpu": c["index"], "uuid": u, "mhz": mhz, "ms": round((time.time() - t0) * 1e3, 2)}

    def release_card(self, u, why):
        """Under self.mu: reset the card's clocks (no holders left, a foreign process, or exit)."""
        c = self.cards[u]
        if c["mhz"] is None:
            return None
        held = time.time() - c["since"]
        try:
            self.nvml.reset(c["h"])
            err = None
        except NvmlError as e:
            err = str(e)
        self.log("released", gpu=c["index"], mhz=c["mhz"], held_s=round(held, 2), why=why, err=err)
        c.update(mhz=None, since=None)
        c["holders"].clear()
        return held

    def unlock(self, cid):
        out = []
        with self.mu:
            st = self.conns.get(cid) or {"cards": set(), "notes": {}}
            for u in sorted(st["cards"]):
                c = self.cards[u]
                rec = {"gpu": c["index"], "mhz": c["mhz"], "note": st["notes"].pop(u, None)}
                if cid in c["holders"]:
                    c["holders"].discard(cid)
                    rec["held_s"] = round(time.time() - c["since"], 2) if c["since"] else None
                    if not c["holders"]:
                        self.release_card(u, "last holder released")
                out.append(rec)
            st["cards"].clear()
            for u, note in st["notes"].items():         # given up early and not looked at yet
                out.append({"gpu": self.cards[u]["index"], "note": note})
            st["notes"].clear()
        return {"ok": True, "released": out}

    def status(self):
        with self.mu:
            cards = {}
            for u, c in self.cards.items():
                try:
                    sm = self.nvml.sm_clock(c["h"])
                except NvmlError:
                    sm = None
                cards[c["index"]] = {"uuid": u, "mhz": c["mhz"], "holders": len(c["holders"]), "sm_mhz_now": sm,
                                     "held_s": round(time.time() - c["since"], 1) if c["since"] else None}
        return {"ok": True, "pid": os.getpid(), "user": self.a.user, "dry_run": self.a.dry_run, "mhz_range": [self.lo, self.hi],
                "up_s": round(time.time() - self.t_start, 1), "cards": cards}

    # --- connections
    def serve_conn(self, s, cid):
        f = s.makefile("rwb", buffering=0)
        try:
            for line in f:
                try:
                    req = json.loads(line)
                    op = req.get("op")
                    if op == "lock":
                        rep = self.lock(cid, req.get("gpu"), req.get("mhz"))
                    elif op == "unlock":
                        rep = self.unlock(cid)
                    elif op == "status":
                        rep = self.status()
                    elif op == "shutdown":
                        self.log("shutdown requested", conn=cid)
                        self.stop.set()
                        rep = {"ok": True}
                    else:
                        rep = {"ok": False, "err": f"unknown op {op!r}"}
                except (ValueError, NvmlError) as e:
                    rep = {"ok": False, "err": str(e)[:300]}
                f.write((json.dumps(rep) + "\n").encode())
        except OSError:
            pass
        finally:
            self.unlock(cid)                              # the connection ended: its locks end with it
            with self.mu:
                self.conns.pop(cid, None)
            try:
                s.close()
            except OSError:
                pass

    def watch(self):
        """Every second: a held card with a compute process of another account is given back at once."""
        while not self.stop.wait(1.0):
            if self.a.max_hours and time.time() - self.t_start > self.a.max_hours * 3600:
                self.log("max-hours reached")
                self.stop.set()
                break
            self.sweep()

    def sweep(self):
        with self.mu:
            for u, c in self.cards.items():
                if c["mhz"] is None:
                    continue
                try:
                    fx = self.foreign(c)
                except NvmlError as e:
                    self.log("process list failed", gpu=c["index"], err=str(e))
                    continue
                if fx:
                    note = {"given_up": "compute process of another account", "procs": fx, "t": time.time(),
                            "after_s": round(time.time() - c["since"], 2)}
                    for cid in c["holders"]:
                        if cid in self.conns:
                            self.conns[cid]["cards"].discard(u)
                            self.conns[cid]["notes"][u] = note
                    self.release_card(u, "compute process of another account")

    def run(self):
        path = self.a.sock
        if os.path.exists(path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(path)
                sys.exit(f"clockd: another clockd answers on {path}")
            except OSError:
                os.unlink(path)                               # left by a clockd that was killed
            finally:
                probe.close()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            srv.bind(path)
        finally:
            os.umask(old)
        if os.geteuid() == 0:
            os.chown(path, self.uid, self.gid)
        os.chmod(path, 0o600)
        srv.listen(16)
        srv.settimeout(0.5)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, lambda *_: self.stop.set())
        threading.Thread(target=self.watch, daemon=True).start()
        self.log("started", pid=os.getpid(), user=self.a.user, sock=path, dry_run=self.a.dry_run,
                 cards={c["index"]: u for u, c in self.cards.items()}, mhz_range=[self.lo, self.hi],
                 max_hours=self.a.max_hours)
        try:
            while not self.stop.is_set():
                try:
                    s, _ = srv.accept()
                except socket.timeout:
                    continue
                pid, uid, gid = struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if uid not in (self.uid, 0):
                    self.log("refused connection", pid=pid, uid=uid)
                    s.close()
                    continue
                with self.mu:
                    self.seq += 1
                    cid = self.seq
                    self.conns[cid] = {"cards": set(), "notes": {}, "pid": pid}
                threading.Thread(target=self.serve_conn, args=(s, cid), daemon=True).start()
        finally:
            with self.mu:
                for u in self.cards:
                    self.release_card(u, "clockd exiting")
            srv.close()
            try:
                os.unlink(path)
            except OSError:
                pass
            self.log("stopped")


class Lease:
    """Client side: one connection that holds one card at a frequency until release() or until the process ends."""

    def __init__(self, gpu, mhz, sock=SOCK, timeout=10.0):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.settimeout(timeout)
        self.s.connect(sock)
        self.f = self.s.makefile("rwb", buffering=0)
        t0 = time.time()
        self.reply = self.ask({"op": "lock", "gpu": str(gpu), "mhz": int(mhz)})
        self.reply["client_ms"] = round((time.time() - t0) * 1e3, 2)
        if not self.reply.get("ok"):
            self.close()
            raise RuntimeError(self.reply.get("err") or "lock refused")

    def ask(self, req):
        self.f.write((json.dumps(req) + "\n").encode())
        line = self.f.readline()
        if not line:
            raise RuntimeError("clockd closed the connection")
        return json.loads(line)

    def release(self):
        try:
            return self.ask({"op": "unlock"})
        finally:
            self.close()

    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


def ask(req, sock=SOCK, timeout=10.0):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(sock)
    f = s.makefile("rwb", buffering=0)
    f.write((json.dumps(req) + "\n").encode())
    line = f.readline()
    s.close()
    return json.loads(line) if line else {"ok": False, "err": "no answer"}


def ctl(argv):
    ap = argparse.ArgumentParser(prog="clockd.py ctl")
    ap.add_argument("what", choices=["status", "shutdown", "hold"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--sock", default=SOCK)
    a = ap.parse_args(argv)
    if a.what == "hold":
        gpu, mhz, secs = a.rest[0], int(a.rest[1]), float(a.rest[2])
        lease = Lease(gpu, mhz, a.sock)
        print(json.dumps(lease.reply), flush=True)
        time.sleep(secs)
        print(json.dumps(lease.release()), flush=True)
        return 0
    rep = ask({"op": a.what}, a.sock)
    print(json.dumps(rep, indent=1))
    return 0 if rep.get("ok") else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "ctl":
        return ctl(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="the only account (besides root) that may ask for locks")
    ap.add_argument("--gpu", action="append", required=True, help="a card clockd may lock (repeat): nvidia-smi index or UUID")
    ap.add_argument("--sock", default=SOCK)
    ap.add_argument("--mhz-range", default="1000-2600", help="frequencies a client may ask for")
    ap.add_argument("--max-hours", type=float, default=24.0, help="release everything and exit after this long (0: never)")
    ap.add_argument("--log", help="append a JSON line per event here (owned by --user)")
    ap.add_argument("--dry-run", action="store_true", help="test only: everything except setting the clocks; no root needed")
    a = ap.parse_args()
    if os.geteuid() != 0 and not a.dry_run:
        sys.exit("clockd: setting GPU clocks needs root")
    Clockd(a).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
