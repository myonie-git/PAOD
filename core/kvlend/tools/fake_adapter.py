#!/usr/bin/env python3
"""A stand-in for the lending adapter (no engine, no GPU), for testing the daemon's side of kvlend.

  fake_adapter.py DIR [LENDABLE_MIB] [LEND_MS]
Answers lend / return / pids commands like the real adapter (lends LENDABLE_MIB at most, LEND_MS after the command).
Touch DIR/trigger_reclaim to make it take everything back: reclaim_seq goes up at once, and the reclaim is complete
when every process the daemon named for lent memory has exited (that is when the real adapter can map memory again).
Its log (DIR/fake.log) has, per reclaim, the time from the trigger until those processes were gone.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adapter"))
import kvlend_proto as P

d = sys.argv[1]
lendable = int(sys.argv[2]) << 20 if len(sys.argv) > 2 else 60000 << 20
lend_ms = float(sys.argv[3]) if len(sys.argv) > 3 else 200
BB = 8 << 20
S = {"tags": {}, "pids": {}, "phase": "idle", "cmd_read": P.last_command_seq(d), "cmd_done": 0, "reclaim_seq": 0, "reclaim": None,
     "pend": [], "last": None, "lw": 0}
S["cmd_done"] = S["cmd_read"]


def log(e):
    e["t"] = round(time.time(), 4)
    with open(os.path.join(d, "fake.log"), "a") as f:
        f.write(json.dumps(e) + "\n")


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


while True:
    now = time.time()
    for m in P.commands_after(d, S["cmd_read"]):
        S["cmd_read"] = m["seq"]
        op, tag = m.get("op"), m.get("tag")
        if op == "pids":
            S["pids"][tag] = m.get("pids") or []
            S["cmd_done"] = m["seq"]
        elif op == "lend":
            if S["phase"] == "reclaiming":
                S["tags"][tag] = {"blocks": 0, "bytes": 0, "done": True, "refused": "the service is taking its memory back"}
                S["cmd_done"] = m["seq"]
            else:
                S["phase"] = "lending"
                S["pend"].append((now + lend_ms / 1000.0, m))
        elif op == "return":
            S["tags"].pop(tag, None)
            S["pids"].pop(tag, None)
            S["cmd_done"] = m["seq"]
    for k in list(S["pend"]):
        if now >= k[0]:
            S["pend"].remove(k)
            m = k[1]
            used = sum(t["bytes"] for t in S["tags"].values())
            got = min(int(m["bytes"]), lendable - used) // BB * BB
            if got < int(m["bytes"]):
                got = (int(m["bytes"]) + BB - 1) // BB * BB if lendable - used >= int(m["bytes"]) else got
            S["tags"][m["tag"]] = {"blocks": got // BB, "bytes": got, "done": True, "refused": None}
            S["cmd_done"] = m["seq"]
            if not S["pend"]:
                S["phase"] = "idle"
            log({"ev": "lent", "tag": m["tag"], "mib": got >> 20})
    if os.path.exists(os.path.join(d, "trigger_reclaim")):
        os.unlink(os.path.join(d, "trigger_reclaim"))
        if S["tags"]:
            S["reclaim_seq"] += 1
            S["phase"] = "reclaiming"
            S["reclaim"] = {"seq": S["reclaim_seq"], "t": now, "reason": "test", "lent_blocks": sum(t["blocks"] for t in S["tags"].values()),
                            "free_at_trigger": 0, "waiting": 0, "running": 0}
            S["victims"] = [p for ps in S["pids"].values() for p in ps]
            log({"ev": "reclaim_start", "seq": S["reclaim_seq"], "pids": S["victims"]})
        else:
            log({"ev": "trigger_ignored", "why": "nothing lent"})
    if S["phase"] == "reclaiming" and not any(alive(p) for p in S["victims"]):
        R = S["reclaim"]
        log({"ev": "reclaim_done", "seq": R["seq"], "pids_gone_ms": round((now - R["t"]) * 1e3, 1)})
        S["tags"], S["pids"], S["phase"] = {}, {}, "idle"
    used = sum(t["bytes"] for t in S["tags"].values())
    st = {"pid": os.getpid(), "usable": True, "err": None, "block_bytes": BB, "total_blocks": 10000, "free_blocks": 5000,
          "reserve_blocks": 320, "lent_blocks": used // BB, "phase": S["phase"], "cmd_done": S["cmd_done"],
          "lendable_bytes": 0 if S["phase"] == "reclaiming" else max(0, lendable - used), "tags": S["tags"],
          "reclaim_seq": S["reclaim_seq"], "reclaim": S["reclaim"]}
    if st != S["last"] or now - S["lw"] > 0.5:
        S["last"], S["lw"] = dict(st), now
        st["t"] = now
        P.write_json(os.path.join(d, P.STATE), st)
    time.sleep(0.002)
