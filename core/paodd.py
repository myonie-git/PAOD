#!/usr/bin/env python3
"""paodd: the node daemon of PAOD.

What it runs and owns
  - one paod-arbiter for the managed cards (gate blocks, exclusive windows)
  - one forwarder per declared service (HTTP relay in front of the engine's port; publishes how long the
    service may be held, which the arbiter uses to size windows)
  - a UNIX socket on which `paod-run` asks it to start processes. The daemon, not the user's shell,
    starts them, so every managed process gets the right library preloaded, the right CPUs, a place in
    the per-card queue, and a time limit:
      host  (a serving engine): libpaod_host.so preloaded, kept off the reserved cores
      guest (a measurement command): queued per card (one at a time by default), libpaod_guest.so
            preloaded, bound to its card, run on the preparation cores, told which reserved core its
            timed section may use (PAOD_CLEAN_CPU), killed when it exceeds its time limit
  - a job log (jobs.jsonl) and a status request

It runs as an ordinary user (it then serves only that user) or as root (it serves every user and starts
each process under the caller's identity; see --device-group for card admission).

  paodd.py --gpu 7 --service 8377:8378:interactive:7 --clean-cpu 7=auto [arbiter options]

  --gpu INDEX|UUID            managed card (repeat). INDEX is nvidia-smi's (PCI order).
  --service L:U:TIER:GPU      relay port L to the engine's port U; TIER interactive|server; GPU as above.
                              L = U (as root): the engine keeps its port and clients keep using it. New connections
                              to that port on this host are redirected by the kernel (iptables) to the forwarder, which
                              takes a port of its own; while the forwarder is down they go straight to the engine.
                              Removed when the daemon stops; paodd.py --clear-redirects removes those of a daemon that
                              was killed.
                              The tier can be changed while everything runs: paod-run --set-tier TIER
                              GPU=0+1+2+3: a service that spans those cards (tensor parallel, one worker process
                              per card). The cards share one gate (the first card's block): one closing stops all
                              workers, and a window is given to one waiting guest on each card at the same time.
                              Each card keeps its own queue of guests and its own reserved core.
  --clean-cpu GPU=CPUS|auto   reserved core for timed sections on that card ("48,112" = both hyperthreads). auto: the
                              last physical core of the card's NUMA node that is free; the node's cores are timed first
                              and one more than 15 % slower than the median is skipped (--no-core-check: not timed;
                              --slow-cpus LIST, --cpus-in-use LIST: never picked)
  --guests-per-gpu N          guest commands admitted at once per card (default 1)
  --guest-timeout S           default time limit of a guest command (default 900)
  --device-group NAME|GID     (root) processes started through the daemon get this supplementary group;
                              pair it with device nodes restricted to that group to make the daemon the
                              only way onto the card
  --run-as USER               (root) the arbiter, the forwarder and nvidia-smi run as this account, with the
                              device group; the root process itself only starts and ends processes
  --reserved-cgroup PATH      cgroup whose cpuset is the reserved core; guests enter it for their timed section. If it
                              is a threaded cgroup, only the timing thread enters it; the other threads of the guest stay
  --prep-cgroup PATH          in its threaded sibling PATH on the ordinary cores, where the daemon starts guests
  --no-keep-awake             by default, while a guest job runs on a card that has a reserved core, that core is kept
                              awake with an idle-priority spin loop (build/paod-awake; needs no privileges); this turns it off
  --run-dir DIR               socket, logs (default /dev/shm/paodd-<uid>)
  --forwarder PATH            forwarder.py to run for --service (default: ../forwarder.py)
  --arbiter-arg ARG           passed to paod-arbiter (repeat), e.g. --arbiter-arg=--max-window-us --arbiter-arg=20000
  --forwarder-arg ARG         passed to every forwarder (repeat), e.g. --forwarder-arg=--net-gaps
  --policy standard|minimal|experimental
                              which rules decide the windows and how guests run (default standard). It only puts flags
                              in front of --arbiter-arg / --forwarder-arg and sets guest defaults; those flags and the
                              --auto-window / --no-auto-window options given here still win. Written to <run-dir>/policy.json.
                                standard      the recommended rules: forwarder --capacity-guard --net-gaps --backstop 0.97
                                              --guard-window 120; arbiter --duty-headroom --max-window-us 60000
                                              --kill-overrun-us 1000000 (a guest still on the card 1 s after its window
                                              was taken back is killed; guests in a training's waits end themselves
                                              the same way, PAOD_KILL_OVERRUN_US); guests
                                              with PAOD_AUTO=1 (all their GPU work in windows, timed trials found from
                                              CUDA events); the timing thread stays on the reserved core from its first
                                              window
                                minimal       every program's built-in defaults: slack fraction 0.7, 20 ms window cap,
                                              no capacity rule; guests' untimed work is not put into windows
                                experimental  per-request latency accounting and credit windows: forwarder
                                              --latency-bank --net-gaps; arbiter --slack-fraction 1.0 --credit-borrow
                                              --step-duty --max-window-us 60000; guests with PAOD_AUTO=1 and on the
                                              reserved core only while they hold a window
  --auto-window / --no-auto-window   set or leave out PAOD_AUTO=1 for guests, whatever the policy says
  --lock-clocks MHZ           hold a card's GPU clock at MHZ while a guest job runs on it, released when the last one
                              ends (the service runs at that clock for the same time). A card that has just served is
                              hotter and boosts lower than an idle one; at a clock it sustains hot (2160 on an RTX 4090)
                              the readings no longer depend on that. Done by clockd.py (root, started separately); a job
                              whose card cannot be locked is refused. Off by default.
  --clock-agent PATH          clockd's socket (default /run/paod-clockd.sock)
  --autopatch replace|wrap    how a known harness (KernelBench) is handled in guests: replace (default) swaps its timing
                              function for the windowed one; wrap keeps its own function under automatic windowing and
                              replaces readings from windows that were not clean. --no-autopatch leaves it alone

Lending a service's free KV-cache memory (kvlend/, vLLM 0.34, single-card services)
  --kv-lend CARD              the serving engine on CARD lends free KV memory. With the libraries installed for the node
                              (/etc/ld.so.preload lists libpaod_host.so and libpaod_kvlend.so) the engine is started
                              as always, by anyone; the daemon makes <gate dir>/kvlend-<GPU UUID>, where the engine's
                              adapter finds it. --kv-lend PORT (a --service engine port) instead: the engine is started with
                              paod-run --host --kv-lend PORT -- vllm serve ... (adapter and library through its environment).
  --train-lend CARD           the training job on CARD lends the memory PyTorch keeps cached but unused, while it pauses (a
                              checkpoint, an evaluation, a wait): installed for the node, the job runs as always. The daemon
                              sees a pause in the card's gate block (no submitting call for --train-idle-s, 2 s), learns the
                              job's usual pause, and lends only to commands whose time limit is at most --train-guest-frac
                              (0.5) of what is left of it: a release command makes the job's hook call torch.cuda.empty_cache.
                              When the job submits work again, or an allocation of it finds no memory (the library then waits
                              for the memory), the burst tests on that card are stopped at once.
                              A guest started with  paod-run --mem MIB --may-borrow  that does not fit into the card's free
                              memory runs on lent memory. When the service needs it back (a burst), the daemon stops every
                              process on lent memory of that card at once, tells its caller ("the service took its memory
                              back", output void) and starts the command again once the card can lend again.
  --lend-max-s S              only commands whose time limit is at most S get lent memory (default 300); a longer one that
                              needs it is refused, with a message
  --lend-keep-mib MIB         free memory kept on the card besides the command's own need (default 1024)
  --lend-wait-s S             how long a command waits for the card to be able to lend (default 300)
  --lend-cooldown-s S         no new lending on a card for S seconds after its service took memory back (default 10)
  --max-restarts N            how often a stopped command is started again (default 2; paod-run --max-restarts)
  --reclaim-grace-ms MS       stop with SIGTERM and SIGKILL MS later; 0 (default): SIGKILL at once

Lending the waits of a training job on several cards (bubble/: data parallel and pipeline parallel)
  --bubble CARDS[=RULE]       CARDS (0+1+2+3) run one training job, started with
                                  paod-run --host --bubble [--gpu CARD] -- torchrun ... train.py ...
                              or, with the libraries installed for the node (/etc/ld.so.preload lists libpaod_host.so
                              and libppb2.so), started as always, by anyone: its processes then find the settings in
                              <gate dir>/bubble-<GPU UUID>, which the daemon writes for each card of the group.
                              The job runs as given; its processes get libpaod_host.so and libppb2.so preloaded. In
                              data parallelism a rank that reaches the step's first gradient all-reduce before the
                              slowest rank waits there; in pipeline parallelism a stage waits for its neighbours. The
                              library holds the rank in front of the call it would wait in anyway and lends its card
                              for that time. A guest on one of these cards (paod-run --gpu N -- ..., unchanged) gets
                              such a wait as its window: nobody is stopped for it. Only when no wait has come for
                              --bubble-fallback-ms does its request go to the arbiter, which holds the job at the gate
                              as on any card. One guest command at a time per card (--guests-per-gpu 1).
                              RULE for data parallelism: plain (default): hold from a rank's arrival at the first
                              all-reduce until the last other rank has arrived; slack: hold only while the rank's
                              predicted end of the step stays before the others'. A PP2_* variable in the job's own
                              environment wins over the rule's.
  --bubble-fallback-ms MS     a guest that has found no wait for MS (default 2000) takes an ordinary window; 0: never
                              while the job is on the card (the guest then waits for as long as its request allows).
                              Each such window stops the whole job for its length, so MS bounds that cost: at most one
                              window (20 ms by default) per MS on each card
"""
import argparse
import json
import mmap
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
sys.path.insert(0, HERE)
import clockd  # noqa: E402  (the client side only; the daemon never sets clocks itself)
sys.path.insert(0, os.path.join(HERE, "kvlend", "adapter"))
import kvlend_proto  # noqa: E402  (the file protocol with the lending adapter inside an engine)
KVLEND_ADAPTER = os.path.join(HERE, "kvlend", "adapter")
SO_PEERCRED = 17
STD_TIERS = ("interactive", "server")    # the forwarder knows these two sets of limits
BUBBLE_LIB = os.path.join(BUILD, "libppb2.so")
# --bubble CARDS=RULE: what the training job's processes get in their environment (bubble/README.md). Both rules
# concern data parallelism; a pipeline-parallel job holds its waits between stages under either.
BUBBLE_RULES = {
    "plain": {"PP_BUBBLE_HARVEST": "1", "PP2_GATE": "1", "PP2_SLACK": "1", "PP2_SLACK_WAIT": "1", "PP2_TRACE_COLL": "0"},
    "slack": {"PP_BUBBLE_HARVEST": "1", "PP2_GATE": "1", "PP2_SLACK": "1", "PP2_TRACE_COLL": "0"},
}

# --policy: flags put in front of the user's own --arbiter-arg / --forwarder-arg (later flags win in both programs),
# and defaults for guests. "minimal" adds nothing: every program's built-in defaults.
POLICIES = {
    "standard": {"arbiter": ["--duty-headroom", "--max-window-us", "60000", "--kill-overrun-us", "1000000"],
                 "forwarder": ["--capacity-guard", "--net-gaps", "--backstop", "0.97", "--guard-window", "120"],
                 "auto_window": True, "clean_cpu_per_window": False},
    "minimal": {"arbiter": [], "forwarder": [], "auto_window": False, "clean_cpu_per_window": False},
    "experimental": {"arbiter": ["--slack-fraction", "1.0", "--credit-borrow", "--step-duty", "--max-window-us", "60000",
                                 "--kill-overrun-us", "1000000"],
                     "forwarder": ["--latency-bank", "--net-gaps"], "auto_window": True, "clean_cpu_per_window": True},
}


REDIR_FROM = "127.0.0.2"     # the source address of the forwarders' connections to their engines (never redirected)


class PortRedirect:
    """--service PORT:PORT:...: the engine keeps its port and the clients keep using it. New TCP connections to PORT on
    this host are redirected by the kernel (iptables nat, REDIRECT) to the forwarder's own port; the forwarder reaches
    the engine from REDIR_FROM, which the rule leaves alone. Rules live in a chain of this daemon (PAOD-<pid>), jumped
    to from PREROUTING (remote clients) and OUTPUT (clients on this host); chains of daemons that no longer run are
    removed at start. Connections opened before a rule exists keep going straight to the engine until they reconnect.
    Needs root and the iptables tool."""

    def __init__(self):
        self.chain = f"PAOD-{os.getpid()}"
        self.on_ports = {}
        if not shutil.which("iptables"):
            sys.exit("--service PORT:PORT needs the iptables tool")
        self.gc()
        self.ipt("-N", self.chain)
        for hook in ("PREROUTING", "OUTPUT"):
            self.ipt("-I", hook, "1", "-j", self.chain)

    @staticmethod
    def ipt(*args, check=True):
        r = subprocess.run(["iptables", "-w", "-t", "nat", *args], capture_output=True, text=True)
        if check and r.returncode != 0:
            raise RuntimeError(f"iptables {' '.join(args)}: {r.stderr.strip()}")
        return r

    @classmethod
    def gc(cls):
        """Remove the chains of daemons that are gone (they did not get to remove their own)."""
        out = cls.ipt("-S", check=False).stdout
        for line in out.splitlines():
            if line.startswith("-N PAOD-"):
                ch = line.split()[1]
                pid = int(ch.split("-")[1]) if ch.split("-")[1].isdigit() else 0
                try:
                    os.kill(pid, 0)
                    alive = pid > 0
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True
                if not alive:
                    cls.drop_chain(ch)
                    log(f"removed the port redirects of a daemon that is gone ({ch})")

    @classmethod
    def drop_chain(cls, ch):
        for hook in ("PREROUTING", "OUTPUT"):
            while cls.ipt("-D", hook, "-j", ch, check=False).returncode == 0:
                pass
        cls.ipt("-F", ch, check=False)
        cls.ipt("-X", ch, check=False)

    def spec(self, port, internal):
        m = ["-p", "tcp", "--dport", str(port), "-m", "addrtype", "--dst-type", "LOCAL"]
        return [m + ["-s", REDIR_FROM, "-j", "RETURN"], m + ["-j", "REDIRECT", "--to-ports", str(internal)]]

    def on(self, port, internal):
        if port in self.on_ports:
            return
        for r in self.spec(port, internal):
            self.ipt("-A", self.chain, *r)
        self.on_ports[port] = internal
        log(f"port {port}: new connections go through the forwarder on port {internal}")

    def off(self, port):
        internal = self.on_ports.pop(port, None)
        if internal is None:
            return
        for r in self.spec(port, internal):
            self.ipt("-D", self.chain, *r, check=False)
        log(f"port {port}: redirect off, connections go straight to the engine")

    def close(self):
        self.drop_chain(self.chain)
        self.on_ports.clear()


def port_open(port, host="127.0.0.1"):
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def free_port():
    with socket.socket() as t:
        t.bind(("0.0.0.0", 0))
        return t.getsockname()[1]


def log(*a):
    print(time.strftime("[paodd %H:%M:%S]"), *a, flush=True)


def gpu_table(ident=None):
    """index -> (uuid, pci bus id). `ident` = Popen identity arguments (never run NVIDIA tools as root:
    the user-space driver may put restricted device nodes back to their default mode)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True, **(ident or {})).stdout
    t = {}
    for line in out.strip().splitlines():
        i, u, b = [x.strip() for x in line.split(",")]
        t[i] = (u, b)
    return t


def cpus_of(spec):
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def core_time(cpu, reps=3, n=1000000):
    """Seconds a fixed integer loop takes on `cpu` (the median of `reps`), timed in a child process pinned there, so that
    the daemon's own affinity is left alone. None if the core cannot be used. The loop runs about 40 ms, longer than
    the scheduler's slice, so that a core shared with a busy process shows up as slow."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            os.sched_setaffinity(0, {cpu})
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                x = 0
                for i in range(n):
                    x += i & 7
                ts.append(time.perf_counter() - t0)
            os.write(w, repr(sorted(ts)[len(ts) // 2]).encode())
        finally:
            os._exit(0)
    os.close(w)
    data = os.read(r, 64)
    os.close(r)
    os.waitpid(pid, 0)
    try:
        return float(data)
    except ValueError:
        return None


_core_times = {}


def auto_clean_cpu(bus, taken=(), slow=(), check=True):
    """The last physical core (all its hyperthreads) of the card's NUMA node that is not in `taken` or `slow`.
    With `check`, every physical core of the node is timed once (core_time) and a core more than 15 % slower than the
    node's median is not picked: a core that runs slower than its peers (a lower clock limit, a firmware setting, a
    neighbour that keeps it busy) makes every CPU-bound trial on it slower too."""
    dom = bus[-12:].lower()
    try:
        node = int(open(f"/sys/bus/pci/devices/{dom}/numa_node").read())
    except OSError:
        node = -1
    if node < 0:
        node = 0
    cpus = sorted(cpus_of(open(f"/sys/devices/system/node/node{node}/cpulist").read().strip()))
    cores, seen = [], set()
    for c in cpus:
        sib = sorted(cpus_of(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()))
        if sib[0] not in seen:
            seen.add(sib[0])
            cores.append(sib)
    med = None
    if check:
        for sib in cores:
            if sib[0] not in _core_times:
                _core_times[sib[0]] = core_time(sib[0])
        ts = sorted(t for t in (_core_times.get(sib[0]) for sib in cores) if t)
        med = ts[len(ts) // 2] if ts else None
    for sib in reversed(cores):
        if set(sib) & (set(taken) | set(slow)):
            continue
        t = _core_times.get(sib[0]) if med else None
        if t and t > 1.15 * med:
            log(f"core {sib} not picked: its test loop took {t * 1e3:.1f} ms, the node's median {med * 1e3:.1f} ms")
            continue
        return sib
    return []


class Daemon:
    def __init__(self, a):
        self.a = a
        self.run_dir = a.run_dir or f"/dev/shm/paodd-{os.getuid()}"
        os.makedirs(self.run_dir, mode=0o755, exist_ok=True)
        self.gid_extra = None
        if a.device_group:
            if a.device_group.isdigit():
                self.gid_extra = int(a.device_group)
            else:
                import grp
                self.gid_extra = grp.getgrnam(a.device_group).gr_gid
        # As root the daemon itself only starts processes. Everything else (arbiter, forwarder, nvidia-smi,
        # paod-stat) runs as an ordinary account that has the device group.
        self.ident = {}
        if os.getuid() == 0:
            import pwd
            name = a.run_as or os.environ.get("SUDO_USER")
            if not name or name == "root":
                sys.exit("running as root needs --run-as USER (the account for the arbiter and the forwarder)")
            pw = pwd.getpwnam(name)
            groups = os.getgrouplist(pw.pw_name, pw.pw_gid)
            if self.gid_extra is not None and self.gid_extra not in groups:
                groups.append(self.gid_extra)
            self.ident = {"user": pw.pw_uid, "group": pw.pw_gid, "extra_groups": groups}
            os.chown(self.run_dir, pw.pw_uid, pw.pw_gid)
        table = gpu_table(self.ident)
        by_uuid = {u: i for i, (u, _) in table.items()}
        self.gpus = {}                          # uuid -> {"index", "bus", "clean", "sem", "slack"}
        for g in a.gpu:
            idx = g if g in table else by_uuid.get(g)
            if idx is None:
                sys.exit(f"unknown card {g}")
            u, b = table[idx]
            self.gpus[u] = {"index": idx, "uuid": u, "bus": b, "clean": [], "slack": None, "tier": None, "slack_by_tier": {},
                            "sem": threading.Semaphore(a.guests_per_gpu), "waiting": 0, "running": 0,
                            "keeper": None, "keeper_refs": 0, "clock": None, "clock_refs": 0}
        self.alias = dict(by_uuid)              # uuid -> index
        self.index_to_uuid = {i: u for i, (u, _) in table.items()}
        self.reserved = set(cpus_of(a.cpus_in_use)) if a.cpus_in_use else set()   # cores other daemons reserved
        for c in a.clean_cpu:                                 # explicit ones first, then "auto" picks around them
            g, spec = c.split("=")
            if spec != "auto":
                u = self.uuid_of(g)
                self.gpus[u]["clean"] = sorted(cpus_of(spec))
                self.reserved.update(self.gpus[u]["clean"])
        for c in a.clean_cpu:
            g, spec = c.split("=")
            if spec == "auto":
                u = self.uuid_of(g)
                self.gpus[u]["clean"] = auto_clean_cpu(self.gpus[u]["bus"], self.reserved, cpus_of(a.slow_cpus),
                                                       check=not a.no_core_check)
                self.reserved.update(self.gpus[u]["clean"])
        all_cpus = os.sched_getaffinity(0)
        self.prep = sorted(all_cpus - self.reserved)
        self.services = []
        for s in a.service:
            l, up, tier, g = s.split(":")
            cards = [self.uuid_of(x) for x in g.replace(",", "+").split("+") if x]
            u = cards[0]
            # a service over several cards: they share the first card's gate block (paod-arbiter --also)
            self.gpus[u]["members"] = cards[1:]
            for m in cards[1:]:
                self.gpus[m]["lead"] = u
            slack = f"/dev/shm/paod-slack.{up}"
            # The forwarder tracks both standard tiers at once (its first tier in `slack`, the other in
            # `slack.<tier>`), so the tier the arbiter protects can be changed later without touching the service.
            extra = [t for t in STD_TIERS if t != tier] if tier in STD_TIERS else []
            self.gpus[u].update(slack=slack, tier=tier,
                                slack_by_tier=dict({tier: slack}, **{t: f"{slack}.{t}" for t in extra}))
            redirect = int(l) == int(up)
            if redirect and os.geteuid() != 0:
                sys.exit(f"--service {l}:{up}:...: keeping the engine's port (a redirect) needs the daemon to run as root")
            self.services.append({"listen": int(l), "upstream": int(up), "tier": tier, "extra": extra, "gpu": u,
                                  "slack": slack, "redirect": redirect,
                                  "fwd_port": free_port() if redirect else int(l)})
        self.redir = PortRedirect() if any(s["redirect"] for s in self.services) else None
        self.t_start = time.time()
        self.lenders = {}                       # card (or engine port) -> lending state (--kv-lend, --train-lend)
        gate_dir = os.environ.get("PAOD_DIR", "/dev/shm/paod-gate")
        for v in a.kv_lend:
            card = [u for u, g in self.gpus.items() if v == u or v == str(g.get("index"))]
            if card:                            # installed for the node: the engine on that card, however started
                u, port = card[0], None
                d = os.path.join(gate_dir, f"kvlend-{u}")
                os.makedirs(d, exist_ok=True)
                os.chmod(d, 0o1777)             # the engine may run as any user; it finds the directory by its card
            else:                               # started through paod-run --host --kv-lend PORT
                svc = [s for s in self.services if str(s["upstream"]) == v]
                if not svc:
                    sys.exit(f"--kv-lend {v}: neither a card of this daemon nor the engine port of a --service")
                u, port = svc[0]["gpu"], int(v)
                d = os.path.join(self.run_dir, f"kvlend-{port}")
                os.makedirs(d, mode=0o700, exist_ok=True)
                if self.ident:
                    os.chown(d, self.ident["user"], self.ident["group"])
            if self.gpus[u].get("members"):
                sys.exit(f"--kv-lend {v}: lending is for services on one card only")
            lender = {"kind": "kv", "port": port, "dir": d, "gpu": u, "seq": kvlend_proto.last_command_seq(d), "mtime": 0,
                      "state": None, "seen_reclaim": None, "last_reclaim_t": 0.0, "borrowers": {}, "lock": threading.Lock(),
                      "kills": []}
            self.lenders[port if port is not None else u] = lender
            self.gpus[u]["lender"] = lender
        for v in a.train_lend:                  # training jobs on these cards lend the memory they keep cached
            card = [u for u, g in self.gpus.items() if v == u or v == str(g.get("index"))]
            if not card:
                sys.exit(f"--train-lend {v}: not a card of this daemon")
            u = card[0]
            if self.gpus[u].get("lender"):
                sys.exit(f"--train-lend {v}: the card already lends from its serving engine (--kv-lend)")
            d = os.path.join(gate_dir, f"trainlend-{u}")
            os.makedirs(d, exist_ok=True)
            os.chmod(d, 0o1777)
            lender = {"kind": "train", "port": None, "dir": d, "gpu": u, "seq": kvlend_proto.last_command_seq(d), "mtime": 0,
                      "state": None, "seen_reclaim": None, "last_reclaim_t": 0.0, "borrowers": {}, "lock": threading.Lock(),
                      "kills": [], "gate_path": os.path.join(gate_dir, f"gate-{u}"), "gate_mm": None, "submits": None,
                      "active_t": time.time(), "paused": False, "pause_start": None, "pauses": [], "need_sig": None,
                      "reclaims": 0, "watch_t": 0.0}
            self.lenders[u] = lender
            self.gpus[u]["lender"] = lender
        self.bubbles = []                       # --bubble: training jobs that lend their waits
        for v in a.bubble:
            spec, _, rule = v.partition("=")
            rule = rule or "plain"
            if rule not in BUBBLE_RULES:
                sys.exit(f"--bubble {v}: rule {rule} is not one of {sorted(BUBBLE_RULES)}")
            try:
                cards = [self.uuid_of(x) for x in spec.replace(",", "+").split("+") if x]
            except ValueError as e:
                sys.exit(f"--bubble {v}: {e}")
            if not 2 <= len(dict.fromkeys(cards)) == len(cards) <= 8:
                sys.exit(f"--bubble {v}: name the 2 to 8 cards of the job, each once")
            if a.guests_per_gpu != 1:
                sys.exit("--bubble: one guest at a time per card. A second guest could be given the gate while the first is "
                         "on the card in a wait of the job (--guests-per-gpu 1)")
            for u in cards:
                g = self.gpus[u]
                if g.get("bubble") or g["slack"] or g.get("lead") or g.get("members"):
                    sys.exit(f"--bubble {v}: card {g['index']} is already a card of another job or of a service")
            grp = {"cards": cards, "rule": rule, "shm": f"/paod-bubble-{os.getuid()}-{self.gpus[cards[0]]['index']}",
                   "jobs": 0, "spec": "+".join(str(self.gpus[u]["index"]) for u in cards)}
            for k, u in enumerate(cards):
                self.gpus[u]["bubble"] = (grp, k)
            self.bubble_shm(grp, fresh=True)
            self.bubble_node_files(grp)
            self.bubbles.append(grp)
        self.children = []                      # (name, Popen, cmd, env)
        self.child_lock = threading.Lock()      # start/restart of children (watch_children, set_tier)
        self.jobs = {}
        self.job_seq = 0
        self.lock = threading.Lock()
        self.clock_mu = threading.Lock()        # --lock-clocks: leases from clockd (a slow clockd must not hold self.lock)
        self.stopping = False
        if a.lock_clocks:
            self.check_clockd()
        self.joblog = open(os.path.join(self.run_dir, "jobs.jsonl"), "a")

    def uuid_of(self, g):
        g = str(g)
        if g in self.gpus:
            return g
        u = self.index_to_uuid.get(g)
        if u not in self.gpus:
            raise ValueError(f"card {g} is not managed")
        return u

    # ---- training waits (--bubble)
    def bubble_shm(self, grp, fresh=False):
        """The shared memory of a --bubble group (the job's PP_BUBBLE_SHM): made here, so that the job and the guests,
        whoever they run as, can all write it. `fresh`: a new, empty one (state of an earlier job is gone)."""
        path = "/dev/shm" + grp["shm"]
        if fresh:
            try:
                os.unlink(path)
            except OSError:
                pass
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        os.fchmod(fd, 0o666)
        os.close(fd)

    def bubble_node_files(self, grp, remove=False):
        """For a job not started through the daemon (libppb2.so installed for the node in /etc/ld.so.preload): the
        settings its processes would get in their environment, in <gate dir>/bubble-<GPU UUID> for each card of the
        group, where the library reads them at its first NCCL call. Readable by every user: the job may run as anyone."""
        gate_dir = os.environ.get("PAOD_DIR", "/dev/shm/paod-gate")
        settings = dict({"PP_BUBBLE_SHM": grp["shm"], "PP_BUBBLE_CARDS": ",".join(grp["cards"])}, **BUBBLE_RULES[grp["rule"]])
        for u in grp["cards"]:
            path = os.path.join(gate_dir, f"bubble-{u}")
            if remove:
                try:
                    os.unlink(path)
                except OSError:
                    pass
                continue
            os.makedirs(gate_dir, exist_ok=True)
            tmp = path + f".{os.getpid()}"
            with open(tmp, "w") as f:
                f.write("".join(f"{k}={v}\n" for k, v in settings.items()))
            os.chmod(tmp, 0o644)
            os.replace(tmp, path)

    def bubble_of(self, req, gpu):
        """The --bubble group a host job belongs to: the one of its card (paod-run --gpu), else the only one."""
        if gpu is not None:
            b = self.gpus[gpu].get("bubble")
            return b[0] if b else None
        return self.bubbles[0] if len(self.bubbles) == 1 else None

    def bubble_stats(self, grp):
        """Per card of the group, what the job's library counted (through its own accessors: bubble/ppb2_stats.py)."""
        try:
            r = subprocess.run([sys.executable, os.path.join(HERE, "bubble", "ppb2_stats.py"), BUBBLE_LIB, "--slots",
                                ",".join(str(k) for k in range(len(grp["cards"])))], capture_output=True, text=True, timeout=10,
                               env=dict(os.environ, PP_BUBBLE_SHM=grp["shm"]), **self.ident)
            d = json.loads(r.stdout or "{}")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            d = {}
        out = {}
        for k, u in enumerate(grp["cards"]):
            v = d.get(f"slot_{k}") or {}
            pid = int(v.get("pid") or 0)
            try:
                alive = pid > 0 and (os.kill(pid, 0) or True)
            except PermissionError:
                alive = True
            except OSError:
                alive = False
            out[self.gpus[u]["index"]] = {
                "pid": pid or None, "alive": alive,
                "holds": sum(v.get(x, 0) for x in ("holds_pure", "holds_comb", "holds_gate")),
                "held_ms": round(sum(v.get(x, 0.0) for x in ("hold_ms_pure", "hold_ms_comb", "hold_ms_gate")), 1),
                "lent_ms": round(sum(v.get(x, 0.0) for x in ("lent_ms_recv", "lent_ms_sr", "lent_ms_coll")), 1),
                "waited_for_guest_ms": (v.get("v1") or {}).get("host_wait_guest_ms"),
                "revoked": v.get("revoked"), "collectives": v.get("colls"), "p2p_groups": v.get("p2p_groups"),
                "timeouts": sum(v.get(x, 0) for x in ("timeouts_pure", "timeouts_comb", "timeouts_gate")),
                "stopped_holding": sum(v.get(x, 0) for x in ("failopen_pure", "failopen_comb", "failopen_gate"))}
        return out

    # ---- children: arbiter, forwarders
    def arbiter_cmd(self):
        cmd = [os.path.join(BUILD, "paod-arbiter"), "--log", self.run_dir]
        for u, g in self.gpus.items():
            if g.get("lead"):                         # shares the gate block of its service's first card
                continue
            cmd += ["--gpu", u + ("=" + g["slack"] if g["slack"] else "")]
            for m in g.get("members", []):
                cmd += ["--also", m]
        return cmd + POLICIES[self.a.policy]["arbiter"] + self.a.arbiter_arg

    def arbiter_flag(self, flag):
        """The value the arbiter gets for `flag` (the policy's, then --arbiter-arg; the last one wins), or None."""
        args, val = POLICIES[self.a.policy]["arbiter"] + self.a.arbiter_arg, None
        for i, x in enumerate(args):
            if x == flag and i + 1 < len(args):
                val = args[i + 1]
            elif x.startswith(flag + "="):
                val = x.split("=", 1)[1]
        return val

    def auto_window(self):
        if self.a.auto_window is not None:
            return self.a.auto_window
        return POLICIES[self.a.policy]["auto_window"]

    def write_policy(self):
        """What decides the windows in this run, next to its logs (the arbiter and the forwarder also print it)."""
        p = POLICIES[self.a.policy]
        rec = {"policy": self.a.policy,
               "arbiter_args": p["arbiter"] + self.a.arbiter_arg,
               "forwarder_args": p["forwarder"] + self.a.forwarder_arg,
               "guests": {"PAOD_AUTO": "1" if self.auto_window() else None,
                          "PAOD_CLEAN_CPU_PER_WINDOW": "1" if p["clean_cpu_per_window"] else None,
                          "autopatch": None if self.a.no_autopatch else self.a.autopatch}}
        with open(os.path.join(self.run_dir, "policy.json"), "w") as f:
            json.dump(rec, f, indent=2)
        log(f"policy {self.a.policy}: {json.dumps(rec)}")

    def start_children(self):
        env = dict(os.environ)
        self.write_policy()
        self.spawn_child("arbiter", self.arbiter_cmd(), env)
        for s in self.services:
            fwd = self.a.forwarder or os.path.join(os.path.dirname(HERE), "forwarder.py")
            host = "0.0.0.0" if s["redirect"] else self.a.listen_host    # redirected remote clients arrive on any address
            cmd = [self.a.python, fwd, "--listen", f"{host}:{s['fwd_port']}", "--upstream", f"127.0.0.1:{s['upstream']}",
                   "--tier", s["tier"], "--shm", s["slack"], "--log-dir", os.path.join(self.run_dir, f"fwd-{s['listen']}")]
            if s["redirect"]:
                cmd += ["--upstream-from", REDIR_FROM]
            if s["extra"]:
                cmd += ["--extra-tier", ",".join(s["extra"])]
            cmd += POLICIES[self.a.policy]["forwarder"] + self.a.forwarder_arg
            self.spawn_child(f"forwarder-{s['listen']}", cmd, env)
        self.redirect_when_ready(wait_s=20)

    def redirect_when_ready(self, wait_s=0.0):
        """Turn on the redirect of every redirected service whose forwarder listens (waiting up to wait_s for them)."""
        if not self.redir:
            return
        t_end = time.time() + wait_s
        while True:
            pending = [s for s in self.services if s["redirect"] and s["listen"] not in self.redir.on_ports]
            for s in pending:
                if port_open(s["fwd_port"]):
                    self.redir.on(s["listen"], s["fwd_port"])
            if not [s for s in self.services if s["redirect"] and s["listen"] not in self.redir.on_ports] \
                    or time.time() >= t_end:
                return
            time.sleep(0.2)

    def spawn_child(self, name, cmd, env):
        lf = open(os.path.join(self.run_dir, name + ".log"), "a")
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True,
                             **self.ident)
        self.children.append((name, p, cmd, env))
        log(f"started {name} pid {p.pid}: {' '.join(cmd)}")

    def watch_children(self):
        while not self.stopping:
            time.sleep(1.0)
            with self.child_lock:
                for k, (name, p, cmd, env) in enumerate(list(self.children)):
                    if p.poll() is not None and not self.stopping:
                        if self.redir and name.startswith("forwarder-"):
                            # let the clients reach the engine directly until the new forwarder listens
                            self.redir.off(int(name.split("-", 1)[1]))
                        log(f"{name} exited with {p.returncode}; restarting")
                        lf = open(os.path.join(self.run_dir, name + ".log"), "a")
                        q = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                             start_new_session=True, **self.ident)
                        self.children[k] = (name, q, cmd, env)
            if self.redir and not self.stopping:
                self.redirect_when_ready()

    def set_tier(self, req):
        """Change the latency tier the arbiter protects on one card: point the arbiter at that tier's slack file
        and restart it. The service, the forwarder and attached hosts are not touched (a restarted arbiter takes
        over the same gate block). Only between measurements: refused while a guest runs or waits on the card."""
        tier = req.get("tier")
        g = req.get("gpu")
        if g is None:
            cands = [u for u, x in self.gpus.items() if x["slack_by_tier"]]
            if len(cands) != 1:
                return {"ok": False, "err": "say which card with --gpu"}
            u = cands[0]
        else:
            u = self.uuid_of(g)
        u = self.gpus[u].get("lead", u)               # a card of a multi-card service: the service's first card
        gi = self.gpus[u]
        if tier not in gi["slack_by_tier"]:
            return {"ok": False, "err": f"card {gi['index']} has no service tracked for tier {tier!r} "
                                        f"(known: {sorted(gi['slack_by_tier'])})"}
        if any(self.gpus[x]["running"] or self.gpus[x]["waiting"] for x in [u] + gi.get("members", [])):
            return {"ok": False, "err": "a guest is running or waiting on this card"}
        if gi["tier"] == tier:
            return {"ok": True, "tier": tier, "changed": False}
        pid = None
        with self.child_lock:
            old = gi["tier"]
            gi["tier"], gi["slack"] = tier, gi["slack_by_tier"][tier]
            for k, (name, p, cmd, env) in enumerate(self.children):
                if name != "arbiter":
                    continue
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                cmd = self.arbiter_cmd()
                lf = open(os.path.join(self.run_dir, name + ".log"), "a")
                q = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                     start_new_session=True, **self.ident)
                self.children[k] = (name, q, cmd, env)
                pid = q.pid
        t_end = time.time() + 5
        ok = False
        while pid is not None and time.time() < t_end:       # the new arbiter writes its pid into the gate block
            txt = subprocess.run([os.path.join(BUILD, "paod-stat"), u], capture_output=True, text=True, **self.ident).stdout
            if f"arbiter pid {pid} " in txt:
                ok = True
                break
            time.sleep(0.05)
        log(f"card {gi['index']}: tier {old} -> {tier}, arbiter pid {pid}, {'in charge' if ok else 'NOT in charge after 5 s'}")
        if not ok:
            return {"ok": False, "err": "the restarted arbiter did not take over within 5 s", "tier": tier}
        return {"ok": True, "tier": tier, "changed": True, "arbiter_pid": pid}

    # ---- the socket
    def serve(self):
        path = os.path.join(self.run_dir, "sock")
        if os.path.exists(path):
            os.unlink(path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        os.chmod(path, 0o666 if os.getuid() == 0 else 0o600)
        srv.listen(64)
        srv.settimeout(0.5)
        log(f"listening on {path}; cards {[g['index'] for g in self.gpus.values()]}; preparation CPUs {len(self.prep)}, "
            f"reserved {sorted(self.reserved)}")
        while not self.stopping:
            try:
                c, _ = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=self.handle, args=(c,), daemon=True).start()
        srv.close()
        os.unlink(path)

    @staticmethod
    def send(c, obj):
        c.sendall((json.dumps(obj) + "\n").encode())

    def handle(self, c):
        fds = []
        try:
            pid, uid, gid = struct.unpack("3i", c.getsockopt(socket.SOL_SOCKET, SO_PEERCRED, struct.calcsize("3i")))
            head, fds, _, _ = socket.recv_fds(c, 8, 3)
            if len(head) < 8:
                return
            n = struct.unpack("<Q", head)[0]
            if n > 4 << 20:
                self.send(c, {"ok": False, "err": "request too large"})
                return
            buf = b""
            while len(buf) < n:
                chunk = c.recv(min(65536, n - len(buf)))
                if not chunk:
                    return
                buf += chunk
            req = json.loads(buf)
            if os.getuid() != 0 and uid != os.getuid():
                self.send(c, {"ok": False, "err": "this daemon serves only its own user"})
                return
            op = req.get("op")
            if op == "status":
                self.send(c, self.status())
            elif op == "tier":
                self.send(c, self.set_tier(req))
            elif op == "run":
                self.run_job(c, req, fds, pid, uid, gid)
            else:
                self.send(c, {"ok": False, "err": f"unknown op {op}"})
        except Exception as e:  # noqa: BLE001  one bad client must not stop the daemon
            log("request failed:", repr(e))
            try:
                self.send(c, {"ok": False, "err": repr(e)[:200]})
            except OSError:
                pass
        finally:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            c.close()

    def status(self):
        st = {"ok": True, "cards": {}, "jobs": [], "children": [(n, p.pid, p.poll()) for n, p, _, _ in self.children]}
        for u, g in self.gpus.items():
            txt = subprocess.run([os.path.join(BUILD, "paod-stat"), u], capture_output=True, text=True, **self.ident).stdout
            lead = self.gpus[g["lead"]] if g.get("lead") else g
            st["cards"][g["index"]] = {"uuid": u, "clean_cpus": g["clean"], "slack": lead["slack"], "tier": lead["tier"],
                                       "shares_gate_of": lead["index"] if lead is not g else None,
                                       "waiting": g["waiting"],
                                       "running": g["running"], "gate": txt.strip().splitlines(),
                                       "clock_mhz": self.a.lock_clocks if g["clock"] is not None else None}
        with self.lock:
            for j in self.jobs.values():
                st["jobs"].append({k: j.get(k) for k in ("id", "role", "pid", "uid", "gpu", "state", "t_submit", "t_start", "argv",
                                                         "attempt", "lent_mib")})
        for grp in self.bubbles:
            st.setdefault("bubble", []).append({"cards": grp["spec"], "rule": grp["rule"], "shm": grp["shm"], "jobs_started": grp["jobs"],
                                                "fallback_ms": self.a.bubble_fallback_ms, "by_card": self.bubble_stats(grp)})
        for port, L in self.lenders.items():
            x = L["state"] or {}
            st.setdefault("lending", {})[port] = {
                "card": self.gpus[L["gpu"]]["index"], "dir": L["dir"], "adapter_alive": self.lender_alive(L),
                "usable": x.get("usable"), "err": x.get("err"), "phase": x.get("phase"),
                "free_blocks": x.get("free_blocks"), "lent_blocks": x.get("lent_blocks"), "reserve_blocks": x.get("reserve_blocks"),
                "lendable_mib": (x.get("lendable_bytes") or 0) >> 20, "reclaims": x.get("reclaim_seq"),
                "borrowers": sorted(L["borrowers"])}
        for sv in self.services:
            st.setdefault("services", []).append({
                "port": sv["listen"], "engine_port": sv["upstream"], "forwarder_port": sv["fwd_port"], "tier": sv["tier"],
                "redirect": None if not sv["redirect"] else ("on" if sv["listen"] in self.redir.on_ports else "off")})
        return st

    # ---- lending (--kv-lend)
    def lender_alive(self, L):
        x = L["state"]
        return bool(x) and time.time() - x.get("t", 0) < 5.0

    def watch_lenders(self):
        """Every 5 ms: read each adapter's state when it changed; on a new reclaim stop the processes on lent memory."""
        while not self.stopping:
            time.sleep(0.005)
            now = time.time()
            for L in self.lenders.values():
                m = kvlend_proto.state_mtime(L["dir"])
                if m and m != L["mtime"]:
                    x = kvlend_proto.read_state(L["dir"])
                    if x is not None:
                        L["mtime"] = m
                        L["state"] = x
                        if L["kind"] == "train":          # the most the training keeps: what it will want back
                            L["hwm"] = max(L.get("hwm") or 0, x.get("reserved_bytes") or 0)
                        rs = x.get("reclaim_seq") or 0
                        if L["seen_reclaim"] is None:
                            L["seen_reclaim"] = rs
                        elif rs > L["seen_reclaim"]:
                            L["seen_reclaim"] = rs
                            self.on_reclaim(L, x, now)
                if L["kind"] == "train" and now - L["watch_t"] >= 0.02:
                    L["watch_t"] = now
                    self.train_watch(L, now)
                for k in list(L["kills"]):                    # --reclaim-grace-ms: SIGKILL after the grace
                    if now >= k[0]:
                        L["kills"].remove(k)
                        try:
                            os.killpg(k[1], signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass

    # ---- lending from training jobs (--train-lend)

    def gate_submits(self, L, pid):
        """the submitting calls the host process `pid` has made on the card (its slot in the card's gate block)"""
        try:
            if L["gate_mm"] is None:
                with open(L["gate_path"], "rb") as f:
                    L["gate_mm"] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            mm = L["gate_mm"]
            for i in range(32):                               # PD_MAX_HOSTS slots of 128 bytes from PD_OFF_HOSTS
                base = 4096 + 128 * i
                if struct.unpack_from("<I", mm, base)[0] == pid:
                    return struct.unpack_from("<Q", mm, base + 32)[0]
        except (OSError, ValueError):
            L["gate_mm"] = None
        return None

    def train_watch(self, L, now):
        """the training's pauses (no submitting call for --train-idle-s), and taking the memory back: when it submits
        work again, or when an allocation of it failed for lack of memory (<dir>/need, written by the library)"""
        pid = (L["state"] or {}).get("pid")
        n = self.gate_submits(L, pid) if pid else None
        if n is not None:
            if L["submits"] is None or n != L["submits"]:
                if L["paused"]:
                    L["pauses"].append(now - L["pause_start"])
                    L["pauses"] = L["pauses"][-20:]
                    L["paused"] = False
                    if L["borrowers"]:
                        self.train_reclaim(L, now, "the training submits work again")
                L["submits"], L["active_t"] = n, now
            elif not L["paused"] and now - L["active_t"] >= self.a.train_idle_s:
                L["paused"], L["pause_start"] = True, L["active_t"]
        try:
            st = os.stat(os.path.join(L["dir"], "need"))
            sig = (st.st_ino, st.st_mtime_ns)
        except OSError:
            sig = None
        if sig is not None and sig != L["need_sig"]:
            first = L["need_sig"] is None and now - self.t_start < 1.0
            L["need_sig"] = sig
            if L["borrowers"] and not first:
                self.train_reclaim(L, now, "an allocation of the training found no memory")

    def train_reclaim(self, L, now, why):
        with L["lock"]:
            victims = list(L["borrowers"].values())
        L["reclaims"] += 1
        stopped = []
        for job in victims:
            job["reclaimed"] = L["reclaims"]
            pid = job.get("pid")
            if pid:
                try:
                    os.killpg(pid, signal.SIGKILL)
                    stopped.append(pid)
                except (ProcessLookupError, PermissionError):
                    pass
        L["last_reclaim_t"] = now
        log(f"card {self.gpus[L['gpu']]['index']}: the training (pid {(L['state'] or {}).get('pid')}) takes its memory back ({why}); "
            f"stopped jobs {[j['id'] for j in victims]} pids {stopped}")
        self.joblog.write(json.dumps({"reclaim": L["reclaims"], "card": self.gpus[L["gpu"]]["index"], "t": now, "why": why,
                                      "jobs": [j["id"] for j in victims], "pids": stopped, "kind": "train"}) + "\n")
        self.joblog.flush()

    @staticmethod
    def train_expected_pause(L):
        p = sorted(L["pauses"][-10:])
        return p[len(p) // 2] if p else None

    def train_lend_for(self, c, gi, L, need_mib, timeout, tag):
        """Free memory for a burst test from the training's cache, during a pause the test fits in: only commands with a
        time limit of at most --train-guest-frac of what is left of the training's usual pause (the median of its last
        pauses) get it. Returns as lend_for."""
        def short_now():
            """what the command lacks, counting as taken what the training gave away and will want back"""
            free = self.card_free_mib(gi)
            out = max(0, (L.get("hwm") or 0) - ((L["state"] or {}).get("reserved_bytes") or 0)) >> 20
            return need_mib + self.a.lend_keep_mib - (free - out), free
        short, free = short_now()
        if short <= 0:
            return {"status": "fits", "free_mib": free}
        if not timeout:
            return {"status": "refused", "why": f"needs {short} MiB of the training's memory on card {gi['index']}, which is "
                                                f"only given to commands with a time limit (--timeout)"}
        t_start = time.time()
        deadline = t_start + self.a.lend_wait_s
        said = False
        while not self.stopping:
            if self.client_gone(c):
                return {"status": "gone"}
            now = time.time()
            exp = self.train_expected_pause(L)
            if now > deadline:
                return {"status": "refused", "why": f"no pause of the training on card {gi['index']} long enough for a "
                                                    f"{timeout:g} s command within {self.a.lend_wait_s:g} s (usual pause: "
                                                    f"{'unknown' if exp is None else format(exp, '.1f') + ' s'})"}
            x = L["state"] or {}
            left = (exp - (now - L["pause_start"])) if (L["paused"] and exp is not None) else 0.0
            ok = (self.lender_alive(L) and x.get("usable") and L["paused"] and now - L["last_reclaim_t"] >= self.a.lend_cooldown_s
                  and timeout <= self.a.train_guest_frac * left)
            if not ok:
                if not said:
                    self.send(c, {"waiting_for_lending": {"card": gi["index"], "mib": short}})
                    said = True
                time.sleep(0.1)
                continue
            with L["lock"]:
                L["seq"] += 1
                seq = L["seq"]
            rel0 = x.get("released_bytes") or 0
            t0 = time.time()
            kvlend_proto.send(L["dir"], seq, {"op": "release", "tag": tag})
            while time.time() - t0 < 10 and not self.stopping and ((L["state"] or {}).get("cmd_done") or 0) < seq:
                time.sleep(0.01)
            ms = round((time.time() - t0) * 1e3, 1)
            got = (((L["state"] or {}).get("released_bytes") or 0) - rel0) >> 20
            free = self.card_free_mib(gi)
            short = need_mib + self.a.lend_keep_mib - free     # now the training's cache may be lent
            if short <= 0 and L["paused"]:
                return {"status": "lent", "tag": tag, "mib": got, "ms": ms, "waited_s": round(t0 - t_start, 2)}
            log(f"card {gi['index']}: the training released {got} MiB, {short} MiB still short for {tag}; waiting for the next pause")
            time.sleep(1.0)
        return {"status": "gone"}

    def on_reclaim(self, L, x, now):
        R = x.get("reclaim") or {}
        with L["lock"]:
            victims = list(L["borrowers"].values())
        sig = signal.SIGTERM if self.a.reclaim_grace_ms > 0 else signal.SIGKILL
        stopped = []
        for job in victims:
            job["reclaimed"] = x.get("reclaim_seq")
            pid = job.get("pid")
            if pid:
                try:
                    os.killpg(pid, sig)
                    stopped.append(pid)
                except (ProcessLookupError, PermissionError):
                    pass
                if sig == signal.SIGTERM:
                    L["kills"].append((now + self.a.reclaim_grace_ms / 1000.0, pid))
        L["last_reclaim_t"] = now
        lag = round((now - R["t"]) * 1e3, 1) if R.get("t") else None
        log(f"card {self.gpus[L['gpu']]['index']}: the service {'on port ' + str(L['port']) if L['port'] else '(pid ' + str(x.get('pid')) + ')'} takes its memory back "
            f"(reclaim {x.get('reclaim_seq')}, {R.get('lent_blocks')} blocks lent, free {R.get('free_at_trigger')}, "
            f"waiting {R.get('waiting')}); stopped jobs {[j['id'] for j in victims]} pids {stopped}, {lag} ms after the adapter")
        self.joblog.write(json.dumps({"reclaim": x.get("reclaim_seq"), "card": self.gpus[L["gpu"]]["index"], "t": now,
                                      "adapter_to_daemon_ms": lag, "jobs": [j["id"] for j in victims], "pids": stopped,
                                      "lent_blocks": R.get("lent_blocks"), "free_at_trigger": R.get("free_at_trigger")}) + "\n")
        self.joblog.flush()

    def card_free_mib(self, gi):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gi["index"])],
                             capture_output=True, text=True, **self.ident).stdout
        return int(out.strip().splitlines()[0])

    def lender_settled(self, L):
        """False while the service still moves lent memory: taking it back, mapping returned memory again, or with a
        command of ours not yet executed. Until then the card shows as free what the stopped or finished borrower left,
        and that memory is the service's: a command started on it would fail for lack of memory, or hold what the
        service is waiting for."""
        x = L["state"]
        if not self.lender_alive(L):
            return True
        return x.get("phase") not in ("reclaiming", "returning") and (x.get("cmd_done") or 0) >= L["seq"]

    def lend_for(self, c, gi, L, need_mib, timeout, tag):
        """Get the memory a command needs beyond the card's free memory lent by the service. Returns
        {"status": "fits"} (nothing to lend), {"status": "lent", "mib", "ms"}, {"status": "refused", "why"} or
        {"status": "gone"} (the caller went away while waiting)."""
        if L["kind"] == "train":
            return self.train_lend_for(c, gi, L, need_mib, timeout, tag)
        t_settle = time.time()
        while not self.lender_settled(L) and time.time() - t_settle < 150 and not self.stopping:
            if self.client_gone(c):
                return {"status": "gone"}
            time.sleep(0.02)
        free = self.card_free_mib(gi)
        short = need_mib + self.a.lend_keep_mib - free
        if short <= 0:
            return {"status": "fits", "free_mib": free}
        if timeout and timeout > self.a.lend_max_s:
            return {"status": "refused", "why": f"needs {short} MiB lent by the service, but lent memory is only given to "
                                                f"commands with a time limit of at most {self.a.lend_max_s:g} s (this one: {timeout:g} s)"}
        t_start = time.time()
        deadline = t_start + self.a.lend_wait_s
        said = False
        short_tries = 0
        while not self.stopping:
            if self.client_gone(c):
                return {"status": "gone"}
            now = time.time()
            if now > deadline:
                x = L["state"] or {}
                return {"status": "refused", "why": f"the service on card {gi['index']} could not lend {short} MiB within "
                                                    f"{self.a.lend_wait_s:g} s (it can lend {(x.get('lendable_bytes') or 0) >> 20} MiB now)"}
            x = L["state"] or {}
            ready = (self.lender_alive(L) and x.get("usable") and x.get("phase") in ("idle", "lending", "returning")
                     and now - L["last_reclaim_t"] >= self.a.lend_cooldown_s
                     and (x.get("lendable_bytes") or 0) >= short << 20)
            if not ready:
                if not said:
                    self.send(c, {"waiting_for_lending": {"card": gi["index"], "mib": short}})
                    said = True
                time.sleep(0.1)
                continue
            if not self.lender_settled(L):                    # the card's free memory is not what it shows now
                time.sleep(0.05)
                continue
            free = self.card_free_mib(gi)                     # it may have changed while waiting
            short = need_mib + self.a.lend_keep_mib - free
            if short <= 0:
                return {"status": "fits", "free_mib": free}
            with L["lock"]:
                L["seq"] += 1
                seq = L["seq"]
            reclaims = x.get("reclaim_seq")
            t0 = time.time()
            kvlend_proto.send(L["dir"], seq, {"op": "lend", "tag": tag, "bytes": short << 20})
            got = None
            while time.time() - t0 < 60 and not self.stopping:
                y = L["state"] or {}
                if (y.get("reclaim_seq") or 0) != (reclaims or 0):
                    break
                tg = (y.get("tags") or {}).get(tag)
                if (y.get("cmd_done") or 0) >= seq and tg is not None and tg.get("done"):
                    got = tg
                    break
                time.sleep(0.01)
            ms = round((time.time() - t0) * 1e3, 1)
            if got is not None and not got.get("refused") and got.get("bytes", 0) >= short << 20:
                return {"status": "lent", "tag": tag, "mib": got["bytes"] >> 20, "ms": ms, "waited_s": round(t0 - t_start, 2)}
            # refused, short, interrupted by a reclaim or no answer: give back what was lent and try again, waiting longer
            # each time (lending and giving back tens of GiB costs the service driver calls)
            self.give_back(L, tag)
            short_tries += 1
            wait = min(0.5 * 2 ** (short_tries - 1), 8.0)
            got_mib = (got or {}).get("bytes", 0) >> 20
            log(f"card {gi['index']}: lending {short} MiB for {tag} did not complete (got {got_mib} MiB, "
                f"{(got or {}).get('refused') or 'short or interrupted'}); trying again in {wait:g} s")
            time.sleep(wait)
        return {"status": "gone"}

    def give_back(self, L, tag):
        with L["lock"]:
            L["seq"] += 1
            kvlend_proto.send(L["dir"], L["seq"], {"op": "return", "tag": tag})

    def keeper_get(self, gi):
        """--keep-awake: one paod-awake per card while at least one guest job runs there."""
        if not (self.a.keep_awake and gi["clean"]):
            return
        with self.lock:
            gi["keeper_refs"] += 1
            if gi["keeper"] is None or gi["keeper"].poll() is not None:
                # with the card's gate block the keeper sleeps from the grant of a window until the gate opens again:
                # an idle-priority loop is still owed whole time slices (3 ms about once a second) on a busy CPU
                gate = os.path.join(os.environ.get("PAOD_DIR", "/dev/shm/paod-gate"), "gate-" + gi["uuid"])
                cmd = [os.path.join(BUILD, "paod-awake"), str(gi["clean"][0]), self.a.reserved_cgroup or "", gate]
                try:
                    gi["keeper"] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, **self.ident)
                except OSError as e:
                    log(f"cannot start {cmd[0]}: {e}")
                    gi["keeper"] = None

    def keeper_put(self, gi):
        if not (self.a.keep_awake and gi["clean"]):
            return
        with self.lock:
            gi["keeper_refs"] -= 1
            k = gi["keeper"]
            if gi["keeper_refs"] <= 0 and k is not None:
                gi["keeper"] = None
                gi["keeper_refs"] = 0
                k.kill()
                k.wait()

    def check_clockd(self):
        """--lock-clocks: clockd answers and may lock every managed card (else refuse to start)."""
        try:
            st = clockd.ask({"op": "status"}, self.a.clock_agent)
        except OSError as e:
            sys.exit(f"--lock-clocks: no clockd on {self.a.clock_agent}: {e}")
        lo, hi = st.get("mhz_range") or (0, 0)
        theirs = {v["uuid"] for v in (st.get("cards") or {}).values()}
        missing = [g["index"] for u, g in self.gpus.items() if u not in theirs]
        if not st.get("ok") or missing or not lo <= self.a.lock_clocks <= hi:
            sys.exit(f"--lock-clocks {self.a.lock_clocks}: clockd on {self.a.clock_agent} cannot lock cards {missing} "
                     f"or this frequency (its range {lo}-{hi})")
        log(f"clock lock {self.a.lock_clocks} MHz while guest jobs run, through clockd pid {st.get('pid')}")

    def clock_get(self, gi):
        """--lock-clocks: the card is held at the frequency from the first guest job on it to the last; returns what
        clockd said for the job record. Raises if the card cannot be locked."""
        with self.clock_mu:
            if gi["clock"] is None:
                gi["clock"] = clockd.Lease(gi["uuid"], self.a.lock_clocks, self.a.clock_agent)
                log(f"card {gi['index']} held at {self.a.lock_clocks} MHz ({gi['clock'].reply.get('client_ms')} ms)")
                rep = dict(gi["clock"].reply)
            else:
                rep = {"ok": True, "mhz": self.a.lock_clocks, "shared": True}
            gi["clock_refs"] += 1
            return rep

    def clock_put(self, gi):
        """Returns clockd's answer when this was the card's last guest job (how long it was held, whether it was
        given up early because a process of another account appeared on the card), else None."""
        with self.clock_mu:
            gi["clock_refs"] = max(0, gi["clock_refs"] - 1)      # stop() may have dropped the lease already
            if gi["clock_refs"] > 0 or gi["clock"] is None:
                return None
            lease, gi["clock"], gi["clock_refs"] = gi["clock"], None, 0
        try:
            rep = lease.release()
        except (OSError, RuntimeError, ValueError) as e:
            rep = {"ok": False, "err": repr(e)[:200]}
        if not rep.get("ok") or any(r.get("note") for r in rep.get("released") or []):
            log(f"card {gi['index']}: clock release {rep}")
        return rep

    def run_job(self, c, req, fds, cpid, uid, gid):
        role = req.get("role", "guest")
        argv = req["argv"]
        if len(fds) != 3 or not argv:
            self.send(c, {"ok": False, "err": "need a command and three descriptors"})
            return
        gpu = None
        cards = []                                    # a guest may name several cards ("0,1"): an operator on all of them
        if req.get("gpu") is not None or role == "guest":
            g = req.get("gpu")
            if g is None:
                if len(self.gpus) != 1:
                    self.send(c, {"ok": False, "err": "several cards are managed: say which one with --gpu"})
                    return
                g = next(iter(self.gpus))
            try:
                cards = [self.uuid_of(x) for x in str(g).replace("+", ",").split(",") if x]
            except ValueError as e:
                self.send(c, {"ok": False, "err": str(e)})
                return
            gpu = cards[0]
        with self.lock:
            self.job_seq += 1
            jid = self.job_seq
            job = {"id": jid, "role": role, "uid": uid, "gpu": self.gpus[gpu]["index"] if gpu else None, "argv": argv[:8],
                   "state": "queued", "t_submit": time.time(), "t_start": None, "pid": None, "client_pid": cpid}
            self.jobs[jid] = job
        env = dict(req.get("env") or {})
        env["PAOD_DIR"] = os.environ.get("PAOD_DIR", "/dev/shm/paod-gate")
        env["PAOD_JOB"] = str(jid)
        env["PAOD_HOME"] = HERE                # where paod.py is, for programs that call the interface themselves
        pre = env.get("LD_PRELOAD", "")
        cpus = None
        sem = None
        if role == "host":
            env["LD_PRELOAD"] = os.path.join(BUILD, "libpaod_host.so") + (":" + pre if pre else "")
            if req.get("kv_lend") is not None:
                L = self.lenders.get(int(req["kv_lend"]))
                if L is None:
                    self.send(c, {"ok": False, "err": f"this daemon was not started with --kv-lend {req['kv_lend']}"})
                    with self.lock:
                        self.jobs.pop(jid, None)
                    return
                # the engine runs as given (no argument or setting of it changes): the library and the adapter
                # come in through the environment of its process
                env["LD_PRELOAD"] = (os.path.join(BUILD, "libpaod_host.so") + ":" + os.path.join(BUILD, "libpaod_kvlend.so")
                                     + (":" + pre if pre else ""))
                env["PAOD_KVLEND_DIR"] = L["dir"]
                pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = KVLEND_ADAPTER + (":" + pp if pp else "")
            if req.get("bubble"):
                grp = self.bubble_of(req, gpu)
                if grp is None:
                    self.send(c, {"ok": False, "err": "no --bubble group for this job: the daemon has " + (
                        "none" if not self.bubbles else "several, name a card of one with --gpu")})
                    with self.lock:
                        self.jobs.pop(jid, None)
                    return
                # the job runs as given: the gate library and the bubble library come in through its environment, and
                # the library learns the job's cards and their order from PP_BUBBLE_CARDS
                with self.lock:
                    busy = any(self.gpus[u]["running"] or self.gpus[u]["waiting"] for u in grp["cards"])
                    grp["jobs"] += 1
                self.bubble_shm(grp, fresh=not busy)       # guests that are running keep the memory they have mapped
                env["LD_PRELOAD"] = os.path.join(BUILD, "libpaod_host.so") + ":" + BUBBLE_LIB + (":" + pre if pre else "")
                env["PP_BUBBLE_SHM"] = grp["shm"]
                env["PP_BUBBLE_CARDS"] = ",".join(grp["cards"])
                for k, v in BUBBLE_RULES[grp["rule"]].items():
                    env.setdefault(k, v)
                job["bubble"] = grp["spec"]
            cpus = self.prep
            timeout = req.get("timeout_s")
        else:
            gis = [self.gpus[u] for u in dict.fromkeys(cards)]
            gi = gis[0]
            env["LD_PRELOAD"] = os.path.join(BUILD, "libpaod_guest.so") + (":" + pre if pre else "")
            env["PAOD_GPU"] = ",".join(x["uuid"] for x in gis)      # the guest library asks for all of them at once
            env["PAOD_ROLE"] = "guest"       # libraries installed for the node (ld.so.preload) leave it alone
            env["CUDA_VISIBLE_DEVICES"] = env["PAOD_GPU"]
            if self.auto_window():
                env.setdefault("PAOD_AUTO", "1")
            if POLICIES[self.a.policy]["clean_cpu_per_window"]:
                env.setdefault("PAOD_CLEAN_CPU_PER_WINDOW", "1")
            if not self.a.no_autopatch:               # known harnesses time inside windows without being changed
                pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = os.path.join(HERE, "sitecustom") + (":" + pp if pp else "")
                env["PAOD_AUTOPATCH"] = "wrap" if self.a.autopatch == "wrap" else "1"
            if gi["clean"]:
                env["PAOD_CLEAN_CPU"] = str(gi["clean"][0])
            for k in ("PAOD_BUBBLE_LIB", "PAOD_BUBBLE_SHM", "PAOD_BUBBLE_SLOT"):
                env.pop(k, None)
            kill_us = self.arbiter_flag("--kill-overrun-us")
            if kill_us and kill_us != "0":
                env["PAOD_KILL_OVERRUN_US"] = kill_us    # the same rule inside a training's waits (guest_bubble.h)
            if len(gis) == 1 and gi.get("bubble"):    # a card of a training job that lends its waits (guest_bubble.h)
                grp, k = gi["bubble"]
                env["PAOD_BUBBLE_LIB"] = BUBBLE_LIB
                env["PAOD_BUBBLE_SHM"] = grp["shm"]
                env["PAOD_BUBBLE_SLOT"] = str(k)
                env.setdefault("PAOD_BUBBLE_FALLBACK_MS", f"{self.a.bubble_fallback_ms:g}")
            if self.a.reserved_cgroup:
                env["PAOD_RESERVED_CGROUP"] = self.a.reserved_cgroup
            if self.a.prep_cgroup:
                env["PAOD_PREP_CGROUP"] = self.a.prep_cgroup
            cpus = self.prep
            timeout = req.get("timeout_s") or self.a.guest_timeout
            for x in gis:
                x["waiting"] += 1
            self.send(c, {"queued": True, "job": jid, "ahead": max(x["waiting"] - 1 + x["running"] for x in gis)})
            c.settimeout(0.5)
            held = []
            for x in sorted(gis, key=lambda x: str(x["index"])):   # every job takes its cards in the same order
                got = False
                while not got and not self.stopping:          # leave the queue if the client goes away
                    got = x["sem"].acquire(timeout=0.5)
                    if not got and self.client_gone(c):
                        break
                if not got:
                    break
                held.append(x)
            for x in gis:
                x["waiting"] -= 1
            if len(held) != len(gis):
                for x in held:
                    x["sem"].release()
                with self.lock:
                    self.jobs.pop(jid, None)
                return
            sem = gis
            for x in gis:
                x["running"] += 1
                self.keeper_get(x)
        p = None
        clocked = []
        try:
            if sem is not None and self.a.lock_clocks:
                locks = {}
                for x in sem:
                    try:
                        locks[x["index"]] = self.clock_get(x)
                    except (OSError, RuntimeError, ValueError) as e:
                        raise RuntimeError(f"clock lock on card {x['index']} failed: {e}") from None
                    clocked.append(x)
                job["clock"] = locks
            kw = {}
            if os.getuid() == 0:
                import pwd
                pw = pwd.getpwuid(uid)
                groups = os.getgrouplist(pw.pw_name, gid)
                if self.gid_extra is not None and self.gid_extra not in groups:
                    groups.append(self.gid_extra)
                kw = {"user": uid, "group": gid, "extra_groups": groups}
            L = gi.get("lender") if role == "guest" else None
            need = int(req.get("mem_mib") or 0)
            borrow = L is not None and bool(req.get("may_borrow")) and need > 0
            max_restarts = self.a.max_restarts if req.get("max_restarts") is None else int(req["max_restarts"])
            attempt = 0
            while True:
                attempt += 1
                tag = None
                lent = None
                if borrow:
                    job["state"] = "waiting for lent memory"
                    res = self.lend_for(c, gi, L, need, timeout, f"job{jid}.{attempt}")
                    if res["status"] == "gone":
                        return
                    if res["status"] == "refused":
                        self.send(c, {"ok": False, "err": res["why"], "code": 75})
                        self.joblog.write(json.dumps(dict(job, state="refused", t_end=time.time(), why=res["why"], argv=argv)) + "\n")
                        self.joblog.flush()
                        return
                    if res["status"] == "lent":
                        tag, lent = res["tag"], res
                        self.send(c, {"lending": {"card": gi["index"], "mib": res["mib"], "ms": res["ms"], "waited_s": res["waited_s"],
                                                  "attempt": attempt}})
                env["PAOD_ATTEMPT"] = str(attempt)
                t0 = time.time()
                p = subprocess.Popen(argv, cwd=req.get("cwd") or "/", env=env, stdin=fds[0], stdout=fds[1], stderr=fds[2],
                                     start_new_session=True, **kw)
                if self.a.prep_cgroup:                    # a threaded subtree: the guest starts on the ordinary cores
                    try:
                        with open(os.path.join(self.a.prep_cgroup, "cgroup.procs"), "w") as f:
                            f.write(f"{p.pid}\n")
                    except OSError as e:
                        log(f"job {jid}: cannot move it into {self.a.prep_cgroup}: {e}")
                if cpus:                                  # threads created later inherit it
                    try:
                        os.sched_setaffinity(p.pid, cpus)
                    except OSError as e:
                        log(f"job {jid}: cannot set CPUs: {e}")
                job.update(state="running", t_start=t0, pid=p.pid, attempt=attempt, reclaimed=None,
                           lent_mib=lent["mib"] if lent else None)
                if tag is not None:
                    with L["lock"]:
                        L["borrowers"][jid] = job
                        L["seq"] += 1
                        kvlend_proto.send(L["dir"], L["seq"], {"op": "pids", "tag": tag, "pids": [p.pid]})
                self.send(c, {"ok": True, "job": jid, "pid": p.pid, "attempt": attempt})
                code, why = self.wait_job(c, p, timeout, job)
                if tag is not None:
                    with L["lock"]:
                        L["borrowers"].pop(jid, None)
                    if not job.get("reclaimed"):
                        self.give_back(L, tag)
                rec = dict(job, state="done", t_end=time.time(), exit=code, why=why, argv=argv)
                self.joblog.write(json.dumps(rec) + "\n")
                self.joblog.flush()
                if why == "memory reclaimed":
                    retry = attempt <= max_restarts and not self.stopping and not self.client_gone(c)
                    self.send(c, {"interrupted": "the service took its memory back", "attempt": attempt, "retry": retry,
                                  "cooldown_s": self.a.lend_cooldown_s})
                    if retry:
                        continue
                    self.send(c, {"exit": 75, "why": why, "attempts": attempt})
                    break
                self.send(c, {"exit": code, "why": why, "attempts": attempt})
                break
        except Exception as e:  # noqa: BLE001
            self.send(c, {"ok": False, "err": repr(e)[:200]})
            if p is not None and p.poll() is None:
                self.kill_group(p)
        finally:
            rel = {x["index"]: self.clock_put(x) for x in clocked}
            if any(v is not None for v in rel.values()):
                self.joblog.write(json.dumps({"id": jid, "clock_release": rel, "t": time.time()}) + "\n")
                self.joblog.flush()
            if sem is not None:
                for x in sem:
                    self.keeper_put(x)
                    x["running"] -= 1
                    x["sem"].release()
            with self.lock:
                self.jobs.pop(jid, None)

    @staticmethod
    def client_gone(c):
        try:
            d = c.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            return d == b""
        except (BlockingIOError, socket.timeout):
            return False
        except OSError:
            return True

    @staticmethod
    def kill_group(p, sig=signal.SIGTERM):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            pass

    def wait_job(self, c, p, timeout, job=None):
        """Wait for the job. The client may send {"signal": N}; if it disconnects the job is ended. A job that the
        lending watcher stopped because its card's service took its memory back ends with why = memory reclaimed."""
        t_end = time.time() + timeout if timeout else None
        c.settimeout(0.2)
        buf = b""
        why = "exit"
        t_kill = None
        while p.poll() is None:
            try:
                d = c.recv(4096)
                if d == b"":
                    if t_kill is None:
                        why = "client went away"
                        self.kill_group(p)
                        t_kill = time.time() + 5
                else:
                    buf += d
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        m = json.loads(line)
                        if "signal" in m:
                            self.kill_group(p, int(m["signal"]))
            except socket.timeout:
                pass
            except OSError:
                pass
            now = time.time()
            if t_end and now > t_end and t_kill is None:
                why = "time limit"
                log(f"job pid {p.pid} over its time limit of {timeout} s: terminating")
                self.kill_group(p)
                t_kill = now + 5
            if t_kill and now > t_kill:
                self.kill_group(p, signal.SIGKILL)
                t_kill = now + 5
            if self.stopping and t_kill is None:
                why = "daemon stopping"
                self.kill_group(p)
                t_kill = now + 5
        if job is not None and job.get("reclaimed"):
            why = "memory reclaimed"
        return p.returncode, why

    def stop(self):
        self.stopping = True
        if self.redir:
            self.redir.close()
            log("port redirects removed")
        with self.clock_mu:
            for gi in self.gpus.values():
                if gi["clock"] is not None:
                    gi["clock"].close()           # clockd releases the card when the connection ends
                    gi["clock"], gi["clock_refs"] = None, 0
        for gi in self.gpus.values():
            if gi.get("keeper") is not None and gi["keeper"].poll() is None:
                gi["keeper"].kill()
        for name, p, _, _ in self.children:
            if p.poll() is None:
                p.terminate()
        for name, p, _, _ in self.children:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for grp in self.bubbles:
            self.bubble_node_files(grp, remove=True)
            try:
                os.unlink("/dev/shm" + grp["shm"])
            except OSError:
                pass
        log("stopped")


def main():
    if sys.argv[1:] == ["--clear-redirects"]:
        PortRedirect.gc()                       # the chains of daemons that no longer run
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="append", default=[], required=True)
    ap.add_argument("--service", action="append", default=[])
    ap.add_argument("--clean-cpu", action="append", default=[])
    ap.add_argument("--cpus-in-use", default="", help="CPUs that must not be picked by --clean-cpu GPU=auto, e.g. 63,127")
    ap.add_argument("--slow-cpus", default="", help="CPUs known to be slow: never picked by --clean-cpu GPU=auto")
    ap.add_argument("--no-core-check", action="store_true",
                    help="--clean-cpu GPU=auto: do not time the node's cores before picking one")
    ap.add_argument("--guests-per-gpu", type=int, default=1)
    ap.add_argument("--guest-timeout", type=float, default=900)
    ap.add_argument("--device-group", help="group name or numeric gid added to every process started through the daemon")
    ap.add_argument("--run-as", help="(root) account that runs the arbiter, the forwarder and nvidia-smi; default $SUDO_USER")
    ap.add_argument("--reserved-cgroup", help="cgroup of the reserved core(s); a guest moves itself there for its timed "
                                              "section (the daemon must have been started inside the delegated subtree)")
    ap.add_argument("--prep-cgroup", help="with a threaded --reserved-cgroup: its threaded sibling on the ordinary cores. "
                                          "Guests start there, and only their timing thread enters the reserved cgroup")
    ap.add_argument("--no-keep-awake", dest="keep_awake", action="store_false",
                    help="do not keep a card's reserved core awake while a guest job runs there. By default an idle-priority "
                         "spin loop (paod-awake) runs on that core for the length of the job: without it a governor such as "
                         "schedutil leaves the core at its lowest frequency during windows, because the timing thread is only "
                         "awake in them")
    ap.add_argument("--run-dir")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the forwarder (needs aiohttp, uvloop)")
    ap.add_argument("--forwarder", help="path of forwarder.py (default: next to this directory)")
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--arbiter-arg", action="append", default=[])
    ap.add_argument("--forwarder-arg", action="append", default=[])
    ap.add_argument("--no-autopatch", action="store_true",
                    help="do not swap known harnesses' timing functions (KernelBench) for the windowed ones in guests")
    ap.add_argument("--autopatch", choices=["replace", "wrap"], default="replace",
                    help="replace (default): a known harness's timing function (KernelBench) is replaced by the windowed "
                         "one, which runs the trials itself; wrap: the harness keeps its own function under automatic "
                         "windowing, and readings from windows that were not clean are replaced by trials run again "
                         "(needs PAOD_AUTO=1: --policy standard or experimental, or --auto-window)")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="standard",
                    help="standard (default): the recommended rules; minimal: built-in defaults; experimental: latency bank and credit windows (see the top of this file)")
    ap.add_argument("--auto-window", dest="auto_window", action="store_true", default=None,
                    help="set PAOD_AUTO=1 in guests whatever the policy says")
    ap.add_argument("--no-auto-window", dest="auto_window", action="store_false",
                    help="leave PAOD_AUTO out of guests' environment whatever the policy says")
    ap.add_argument("--lock-clocks", type=int, default=0, metavar="MHZ",
                    help="hold a card's GPU clock at MHZ while guest jobs run on it (through clockd.py, which runs as root)")
    ap.add_argument("--clock-agent", default=clockd.SOCK, metavar="PATH", help="clockd's socket")
    ap.add_argument("--kv-lend", action="append", default=[], metavar="CARD",
                    help="the serving engine on CARD (or with this engine PORT) lends free KV-cache memory (see the top)")
    ap.add_argument("--lend-max-s", type=float, default=300)
    ap.add_argument("--lend-keep-mib", type=int, default=1024)
    ap.add_argument("--lend-wait-s", type=float, default=300)
    ap.add_argument("--lend-cooldown-s", type=float, default=10)
    ap.add_argument("--max-restarts", type=int, default=2)
    ap.add_argument("--reclaim-grace-ms", type=float, default=0)
    ap.add_argument("--train-lend", action="append", default=[], metavar="CARD",
                    help="the training job on CARD lends the memory PyTorch keeps cached, during its pauses (see the top)")
    ap.add_argument("--bubble", action="append", default=[], metavar="CARDS[=RULE]",
                    help="the training job on CARDS (0+1+2+3) lends its waits to guests on those cards (see the top)")
    ap.add_argument("--bubble-fallback-ms", type=float, default=2000,
                    help="a guest that has found no wait of the job for this long takes an ordinary window; 0: never")
    ap.add_argument("--train-idle-s", type=float, default=2.0, help="a training is paused after this long without submitting")
    ap.add_argument("--train-guest-frac", type=float, default=0.5,
                    help="a command may use the training's memory if its time limit is at most this share of the pause left")
    a = ap.parse_args()
    d = Daemon(a)
    signal.signal(signal.SIGTERM, lambda *_: setattr(d, "stopping", True))
    signal.signal(signal.SIGINT, lambda *_: setattr(d, "stopping", True))
    d.start_children()
    threading.Thread(target=d.watch_children, daemon=True).start()
    if d.lenders:
        threading.Thread(target=d.watch_lenders, daemon=True).start()
    try:
        d.serve()
    finally:
        d.stop()


if __name__ == "__main__":
    main()
