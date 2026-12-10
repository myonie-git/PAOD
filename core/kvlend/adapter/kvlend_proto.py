"""The file protocol between the node daemon (paodd) and the lending adapter inside a serving engine.

One control directory per lending service (the daemon creates <run-dir>/kvlend-<engine port>):

  state.json       written by the adapter (atomic rename) when something changes and at least every 0.5 s:
                     t, pid, usable, block_bytes, total_blocks, free_blocks, reserve_blocks, lent_blocks,
                     lendable_bytes, phase (idle | lending | returning | reclaiming), cmd_done (last command
                     executed), tags {tag: {blocks, bytes, done, refused}}, reclaim_seq, reclaim {...}, err
  cmd-<seq>.json   written by the daemon (atomic rename), followed by cmdseq (the number); the adapter executes them in
                   seq order and removes the executed ones except the newest:
                     {"op": "lend", "tag": T, "bytes": N}    lend N bytes more (whole free blocks) under tag T
                     {"op": "return", "tag": T}              give back what tag T holds
                     {"op": "pids", "tag": T, "pids": [..]}  processes that use tag T's memory: the adapter stops
                                                             them itself only if the daemon has not done so
                                                             within PAOD_KVLEND_FALLBACK_KILL_S of a reclaim
  adapter.log      the adapter's events, one JSON object per line

reclaim_seq goes up by one each time the service takes everything back (its free blocks fell under the reserve).
The daemon then stops every process that runs on lent memory of that card at once.
"""
import json
import os

STATE = "state.json"


def write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_state(d):
    return read_json(os.path.join(d, STATE))


def _sig(path):
    """what changes with every write of a file written by atomic rename: its inode (a new file each time) and mtime
    (the mtime alone ticks only every few milliseconds, so two writes within one tick look alike)"""
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return 0


def state_mtime(d):
    return _sig(os.path.join(d, STATE))


CMDSEQ = "cmdseq"


def send(d, seq, obj):
    """write command seq, then cmdseq (its number): the adapter looks at cmdseq alone until it changes, so that it does
    not list the directory at every scheduling step"""
    write_json(os.path.join(d, "cmd-%08d.json" % seq), dict(obj, seq=seq))
    write_json(os.path.join(d, CMDSEQ), seq)


def cmdseq_mtime(d):
    return _sig(os.path.join(d, CMDSEQ))


def prune_commands(d, below):
    """remove the command files numbered below `below` (executed ones; the newest stays, for last_command_seq)"""
    try:
        names = os.listdir(d)
    except OSError:
        return
    for n in names:
        if n.startswith("cmd-") and n.endswith(".json") and ".tmp." not in n:
            try:
                k = int(n[4:12])
            except ValueError:
                continue
            if k < below:
                try:
                    os.unlink(os.path.join(d, n))
                except OSError:
                    pass


def commands_after(d, seq):
    """Commands with a sequence number above seq, in order."""
    out = []
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:
        if n.startswith("cmd-") and n.endswith(".json") and ".tmp." not in n:
            try:
                k = int(n[4:12])
            except ValueError:
                continue
            if k > seq:
                out.append((k, n))
    out.sort()
    res = []
    for k, n in out:
        m = read_json(os.path.join(d, n))
        if m is not None:
            res.append(m)
    return res


def last_command_seq(d):
    """The highest command number in the directory (the daemon continues from it after a restart)."""
    best = 0
    try:
        for n in os.listdir(d):
            if n.startswith("cmd-") and n.endswith(".json") and ".tmp." not in n:
                try:
                    best = max(best, int(n[4:12]))
                except ValueError:
                    pass
    except OSError:
        pass
    x = read_json(os.path.join(d, CMDSEQ))
    if isinstance(x, int):
        best = max(best, x)
    return best
