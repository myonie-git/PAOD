"""Training side of lending (started by sitecustomize.py in Python processes on a node where the daemon lends from
training jobs, `paodd --train-lend CARD`). The training runs as it is: no code, setting, argument or launch change.

A thread waits until the process has initialized CUDA, takes the card it uses (the one with the most memory cached by
PyTorch) and, if the daemon lends from that card's training (<gate dir>/trainlend-<GPU UUID>), registers there with
state.json. The daemon sees from the card's gate block when the training has stopped submitting work (a checkpoint, an
evaluation, a wait) and sends `release`: the thread calls torch.cuda.empty_cache(), which gives the memory PyTorch keeps
cached but unused back to the driver, and reports how much; the daemon gives it to burst tests whose time limit fits in
the training's usual pause. From then on an allocation of the training that fails for lack of memory asks the daemon
for it and waits (libpaod_kvlend.so, kv_vmm_train_mode); the daemon also stops the burst tests as soon as the training
submits work again. If the daemon does not stop them within PAOD_TRAINLEND_FALLBACK_KILL_S (5 s) of such a request,
this thread does, for the processes the daemon named.
"""
import json
import os
import sys
import threading
import time

S = {"dir": None, "lib": None, "dev": None, "cmd_read": 0, "cmd_done": 0, "cmd_sig": None, "pids": {}, "released": 0,
     "releases": 0, "last_write": 0.0, "last_state": None, "need_sig": None, "need_t": None, "fallback_done": False,
     "fallback_s": float(os.environ.get("PAOD_TRAINLEND_FALLBACK_KILL_S", "5")), "err": None}
P = None


def _gate_dir():
    return os.environ.get("PAOD_DIR") or "/dev/shm/paod-gate"


def _log(d):
    d["t"] = round(time.time(), 4)
    try:
        with open(os.path.join(S["dir"], "adapter.log"), "a") as f:
            f.write(json.dumps(d) + "\n")
    except (OSError, TypeError):
        pass


def _lib():
    import ctypes
    if S["lib"] is None:
        path = None
        with open("/proc/self/maps") as f:
            for line in f:
                if "libpaod_kvlend" in line:
                    path = line.split(None, 5)[-1].strip()
                    break
        if path:
            lib = ctypes.CDLL(path)
            lib.kv_vmm_train_mode.argtypes = [ctypes.c_char_p]
            S["lib"] = lib
    return S["lib"]


def _device(torch):
    """the card this process trains on: the one with the most memory PyTorch keeps (reserved)"""
    n = torch.cuda.device_count()
    best, most = None, -1
    for i in range(n):
        try:
            r = torch.cuda.memory_reserved(i)
        except Exception:                                  # noqa: BLE001
            r = -1
        if r > most:
            best, most = i, r
    return best if most > 0 else None


def _state(torch, force=False):
    now = time.time()
    dev = S["dev"]
    st = {"pid": os.getpid(), "kind": "train", "usable": S["err"] is None, "err": S["err"], "cmd_done": S["cmd_done"],
          "released_bytes": S["released"], "releases": S["releases"],
          "reserved_bytes": int(torch.cuda.memory_reserved(dev)), "allocated_bytes": int(torch.cuda.memory_allocated(dev))}
    key = {k: v for k, v in st.items() if k not in ("reserved_bytes", "allocated_bytes")}
    if force or key != S["last_state"] or now - S["last_write"] > 0.5:
        S["last_state"], S["last_write"] = key, now
        st["t"] = now
        P.write_json(os.path.join(S["dir"], P.STATE), st)


def _claim(d):
    try:
        with open(os.path.join(d, P.STATE)) as f:
            x = json.load(f)
        pid = int(x.get("pid") or 0)
        if pid and pid != os.getpid() and time.time() - float(x.get("t") or 0) < 5.0:
            os.kill(pid, 0)
            return False
    except (OSError, ValueError):
        pass
    return True


def _release(torch):
    """give PyTorch's cached, unused memory back to the driver"""
    dev = S["dev"]
    before = torch.cuda.memory_reserved(dev)
    t0 = time.time()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved(dev)
    lib = _lib()
    if lib is not None:
        lib.kv_vmm_train_mode(S["dir"].encode())
    S["released"] += max(0, before - after)
    S["releases"] += 1
    _log({"ev": "released", "bytes": int(before - after), "reserved_before": int(before), "reserved_after": int(after),
          "ms": round((time.time() - t0) * 1e3, 1)})


def _fallback():
    """the library asked for memory (<dir>/need); if the daemon has not stopped the burst tests within fallback_s, stop
    the processes it named"""
    try:                                                   # the library removes it once the memory is back
        st = os.stat(os.path.join(S["dir"], "need"))
        need_sig = (st.st_ino, st.st_mtime_ns)
    except OSError:
        S["need_sig"], S["need_t"] = None, None
        return
    now = time.time()
    if need_sig != S["need_sig"]:
        S["need_sig"], S["need_t"], S["fallback_done"] = need_sig, now, False
        return
    if S["fallback_done"] or S["need_t"] is None or now - S["need_t"] < S["fallback_s"]:
        return
    import signal
    S["fallback_done"] = True
    killed = []
    for pids in S["pids"].values():
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
    _log({"ev": "fallback_kill", "pids": killed})


def _serve(torch):
    while True:
        time.sleep(0.1)
        sig = P.cmdseq_mtime(S["dir"])
        if sig != S["cmd_sig"]:
            S["cmd_sig"] = sig
            for c in P.commands_after(S["dir"], S["cmd_read"]):
                S["cmd_read"] = c["seq"]
                op = c.get("op")
                try:
                    if op == "release":
                        _release(torch)
                    elif op == "pids":
                        S["pids"][c.get("tag")] = [int(x) for x in c.get("pids") or []]
                    elif op == "return":
                        S["pids"].pop(c.get("tag"), None)
                except Exception as e:                     # noqa: BLE001
                    S["err"] = repr(e)[:200]
                    _log({"ev": "error", "op": op, "what": S["err"]})
                S["cmd_done"] = c["seq"]
            if S["cmd_done"] > 16:
                P.prune_commands(S["dir"], S["cmd_done"])
        _fallback()
        _state(torch)


def _run():
    try:
        while True:                                        # until this process has initialized CUDA
            time.sleep(1.0)
            torch = sys.modules.get("torch")
            if torch is None:
                continue
            if "vllm" in sys.modules or "sglang" in sys.modules:
                return                                     # serving engines: the KV adapters handle them
            try:
                if not torch.cuda.is_initialized():
                    continue
            except Exception:                              # noqa: BLE001
                continue
            dev = _device(torch)
            if dev is None:
                continue
            break
        uuid = "GPU-" + str(torch.cuda.get_device_properties(dev).uuid)
        d = os.path.join(_gate_dir(), "trainlend-" + uuid)
        if not os.path.isdir(d) or not _claim(d):
            return
        S["dir"], S["dev"] = d, dev
        S["cmd_read"] = S["cmd_done"] = P.last_command_seq(d)
        S["cmd_sig"] = P.cmdseq_mtime(d)
        _log({"ev": "init", "kind": "train", "device": dev, "uuid": uuid, "reserved_bytes": int(torch.cuda.memory_reserved(dev))})
        _state(torch, force=True)
        _serve(torch)
    except Exception as e:                                 # the training must never be disturbed by this thread
        try:
            sys.stderr.write(f"paod trainlend: stopped: {e!r}\n")
        except Exception:                                  # noqa: BLE001
            pass


def start(proto):
    global P
    P = proto
    threading.Thread(target=_run, name="paod-trainlend", daemon=True).start()
