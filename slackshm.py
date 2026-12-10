"""PAOD slack block: a fixed 512-byte little-endian file under /dev/shm (layout in DESIGN.md and
paod_slack.h; keep the three in sync).

Three sections, one writer each, each guarded by its own sequence counter (seqlock): the writer makes
`seq` odd, writes the fields, makes `seq` even. A reader copies the section and retries while seq
was odd or changed. Python writes through mmap with plain stores; on x86-64 (TSO) stores are not
reordered with each other, which is what the seqlock needs. A writer on a weakly ordered CPU needs
explicit release barriers (the C writers use __atomic builtins).

The seq word must be stored and loaded as ONE aligned 8-byte access. struct.pack_into/unpack_from do
not do that (pack_into memsets the field to 0, then writes it byte by byte: a reader saw seq == 0, an
"even" value, in the middle of an update; found by validate/shmstress.c). Seq goes
through memoryview(mm).cast("Q") instead, whose item store is a single aligned 64-bit move
(native byte order = little-endian on x86-64).
"""
import mmap
import os
import struct
import time

MAGIC = 0x4C534F49          # b"IOSL" little-endian
VER_MAJOR, VER_MINOR = 1, 2          # 1.2: credit_hold_us, step_duty_ppm, bank_flags at end of forwarder section
SIZE = 512

HDR = struct.Struct("<IHHIIQQ")              # magic, ver_major, ver_minor, size, creator_pid, created_real_ns, reserved
HDR_OFF = 0

# forwarder section at 64 (192 bytes up to the engine section at 256)
FWD_OFF = 64
FWD = struct.Struct(
    "<Q"        # +0   seq
    "Q"         # +8   publish_mono_ns   CLOCK_MONOTONIC
    "Q"         # +16  publish_real_ns   CLOCK_REALTIME
    "q"         # +24  hold_us           conservative / latency-bank hold
    "q"         # +32  hold_maxtok_us    hold assuming every request runs to max_tokens
    "q"         # +40  arrival_headroom_us  limit for a request arriving during the hold
    "I"         # +48  n_inflight
    "I"         # +52  n_waiting         streaming, no token yet
    "I"         # +56  n_decoding        streaming, >= 1 token
    "I"         # +60  n_nonstream
    "I"         # +64  n_lost            in flight and already past the TTFT limit (excluded from the hold)
    "I"         # +68  bind_kind         0 none 1 ttft 2 tpot 3 arrival 4 nonstream 5 cap 6 cold 7 p99 (backstop) 8 capacity
    "Q"         # +72  bind_req_id
    "I"         # +80  ttft_p50_us       rolling window
    "I"         # +84  ttft_p99_us
    "I"         # +88  tpot_p50_us
    "I"         # +92  tpot_p99_us
    "I"         # +96  window_s
    "I"         # +100 n_ttft_samples
    "I"         # +104 n_tpot_samples
    "I"         # +108 gap_q_us          rolling inter-chunk gap quantile used as one step
    "I"         # +112 limit_ttft_us
    "I"         # +116 limit_tpot_us
    "Q"         # +120 total_requests
    "Q"         # +128 total_tokens
    "Q"         # +136 updates
    "I"         # +144 ttft_res_us       TTFT reserve used for waiting requests / arrivals (0 = cold)
    "I"         # +148 max_hold_us
    "I"         # +152 writer_pid
    "I"         # +156 tier (0 interactive, 1 server, 2 custom)
    "I"         # +160 cap_duty_ppm      largest share of time the service may be held, from its cache's headroom
    "I"         # +164 kv_usage_ppm      KV-cache usage that cap was computed from (peak of the last seconds)
    "I"         # +168 kv_age_ms         age of the engine's figure at publish time
    "I"         # +172 cap_flags         bit 0: cap_duty_ppm is valid (all zero in a file from an older forwarder)
    "q"         # +176 credit_hold_us    borrow-now-pay-later ceiling for single atomic trials
    "I"         # +184 step_duty_ppm     step-pacing duty ceiling max(0, 1 - g / L_tpot_eff) in ppm
    "I"         # +188 bank_flags        bit 0: latency bank active; bit 1: step_duty_ppm valid
)
FWD_FIELDS = ["seq", "publish_mono_ns", "publish_real_ns", "hold_us", "hold_maxtok_us", "arrival_headroom_us",
              "n_inflight", "n_waiting", "n_decoding", "n_nonstream", "n_lost", "bind_kind", "bind_req_id",
              "ttft_p50_us", "ttft_p99_us", "tpot_p50_us", "tpot_p99_us", "window_s", "n_ttft_samples",
              "n_tpot_samples", "gap_q_us", "limit_ttft_us", "limit_tpot_us", "total_requests", "total_tokens",
              "updates", "ttft_res_us", "max_hold_us", "writer_pid", "tier",
              "cap_duty_ppm", "kv_usage_ppm", "kv_age_ms", "cap_flags",
              "credit_hold_us", "step_duty_ppm", "bank_flags"]

# engine-side library section at 256 (64 bytes); reserved, written by the preloaded library
ENG_OFF = 256
ENG = struct.Struct("<QQQQQQQII")
ENG_FIELDS = ["seq", "step_counter", "last_step_boundary_mono_ns", "step_dur_ewma_ns", "step_dur_last_ns",
              "grant_seq", "grant_mono_ns", "writer_pid", "state"]

# gate section at 320 (64 bytes); written by the arbiter: req_seq = number of times it
# held the service, window_us = total time held, request_mono_ns / deadline_mono_ns = start / end of the last hold
GATE_OFF = 320
GATE = struct.Struct("<QQQQQII")
GATE_FIELDS = ["seq", "req_seq", "window_us", "deadline_mono_ns", "request_mono_ns", "writer_pid", "flags"]

assert FWD.size == 192 and FWD_OFF + FWD.size <= ENG_OFF
assert ENG.size == 64 and GATE.size == 48


class Writer:
    """Forwarder side. Creates the file if absent or incompatible; never touches other sections."""

    def __init__(self, path):
        self.path = path
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            st = os.fstat(fd)
            fresh = st.st_size != SIZE
            if not fresh:
                hdr = HDR.unpack(os.pread(fd, HDR.size, 0))
                fresh = hdr[0] != MAGIC or hdr[1] != VER_MAJOR
            if fresh:
                os.ftruncate(fd, 0)
                os.ftruncate(fd, SIZE)
            self.mm = mmap.mmap(fd, SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        if fresh:
            HDR.pack_into(self.mm, HDR_OFF, MAGIC, VER_MAJOR, VER_MINOR, SIZE, os.getpid(), time.time_ns(), 0)
        self.q = memoryview(self.mm).cast("Q")          # aligned 64-bit access to the seq words
        self.seq = self.q[FWD_OFF // 8]
        if self.seq & 1:
            self.seq += 1                        # previous writer died mid-update
        self.pid = os.getpid()

    def publish(self, vals):
        """vals: dict with FWD_FIELDS[1:] (missing -> 0)."""
        mm = self.mm
        self.seq += 1
        self.q[FWD_OFF // 8] = self.seq                             # odd: update in progress
        args = [self.seq] + [int(vals.get(k, 0)) for k in FWD_FIELDS[1:]]
        args[FWD_FIELDS.index("writer_pid")] = self.pid
        body = FWD.pack(*args)
        mm[FWD_OFF + 8:FWD_OFF + FWD.size] = body[8:]
        self.seq += 1
        self.q[FWD_OFF // 8] = self.seq                             # even: consistent

    def close(self):
        self.q.release()
        self.mm.close()


def read_section(mm, off, st, fields, tries=1000):
    q = memoryview(mm).cast("Q")                    # single aligned 64-bit loads of seq
    try:
        for _ in range(tries):
            s1 = q[off // 8]
            if s1 & 1:
                continue
            raw = bytes(mm[off:off + st.size])
            s2 = q[off // 8]
            vals = st.unpack(raw)
            if s1 == s2 and vals[0] == s1:
                return dict(zip(fields, vals))
        raise RuntimeError("seqlock: no consistent snapshot")
    finally:
        q.release()


def read_block(path):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), SIZE, mmap.MAP_SHARED, mmap.PROT_READ)
    try:
        hdr = dict(zip(["magic", "ver_major", "ver_minor", "size", "creator_pid", "created_real_ns", "reserved"],
                       HDR.unpack_from(mm, 0)))
        if hdr["magic"] != MAGIC:
            raise ValueError("bad magic")
        return {"header": hdr, "forwarder": read_section(mm, FWD_OFF, FWD, FWD_FIELDS),
                "engine": read_section(mm, ENG_OFF, ENG, ENG_FIELDS),
                "gate": read_section(mm, GATE_OFF, GATE, GATE_FIELDS)}
    finally:
        mm.close()
