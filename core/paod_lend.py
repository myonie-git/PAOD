"""Use device memory that a serving engine on the same card already holds, instead of memory of one's own.

The engine side is libpaod_host.so with PAOD_LEND=1 (host.c, "lending"): it writes down which parts of the
engine's device memory hold which bytes of which file (the model's weights), and exports those allocations.

How the memory is mapped here depends on how the engine exports it:
  - VMM (PAOD_LEND=1, an engine process that sees one GPU): mapped read-only by the GPU's page tables. A write from
    this process faults here and leaves the engine's bytes as they were. This protects the engine from bugs in a test
    (an in-place operation, a kernel that writes out of bounds), not from a process that sets out to write: whoever
    holds the handle chooses the access of its own mapping, and this library only ever asks for read access.
  - CUDA IPC (PAOD_LEND=ipc, or an engine process that sees several GPUs, where VMM memory would break the CUDA IPC
    between its workers): mapped writable. Treat it as read-only: no in-place operation, no kernel under test that
    writes its inputs. is_hw_readonly() tells which kind a tensor is.
Only processes of the engine's own user can borrow: the tables and sockets are in the gate directory, mode 0600.

    import paod_lend
    tensors, stats = paod_lend.shared_safetensors("/models/x/model-00001-of-00004.safetensors")
        # name -> torch tensor that IS the engine's copy of that tensor (same file, same offset, same length);
        # tensors the engine does not hold that way are missing from the result (load those yourself)
    x = paod_lend.dummy((16, 1024, 2048), torch.float32)
        # a tensor of that shape whose contents are whatever the engine's weights look like in that type:
        # an input for a timing test that needs no memory of its own

Both need this process to be on the engine's card, with its CUDA context created (any torch.cuda call does it).
"""
import atexit
import ctypes
import glob
import json
import os
import socket
import struct

LEND_DIR_DEFAULT = "/dev/shm/paod-gate"
# safetensors type -> (numpy-style type string of the same width, torch type name or None when as_tensor gives it)
_TYPES = {"F16": ("<f2", None), "BF16": ("<i2", "bfloat16"), "F32": ("<f4", None), "F64": ("<f8", None),
          "I64": ("<i8", None), "I32": ("<i4", None), "I16": ("<i2", None), "I8": ("|i1", None), "U8": ("|u1", None),
          "BOOL": ("|b1", None)}
_TORCH_TYPES = {"float16": "<f2", "bfloat16": "<i2", "float32": "<f4", "float64": "<f8", "int64": "<i8",
                "int32": "<i4", "int16": "<i2", "int8": "|i1", "uint8": "|u1"}

_lib = None
_opened = {}            # (pid, base) -> address of that allocation in this process
_next = 0               # dummy(): where the next borrowed tensor starts, so that inputs do not all overlap


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _AccessDesc(ctypes.Structure):
    _fields_ = [("loc_type", ctypes.c_int), ("loc_id", ctypes.c_int), ("flags", ctypes.c_int)]


class _Mem:
    """What torch.as_tensor needs to see device memory it did not allocate."""

    def __init__(self, ptr, typestr, shape, ro=False):
        self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": typestr, "data": (int(ptr), bool(ro)),
                                         "version": 2, "strides": None}


def _driver():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL("libcuda.so.1")
        op = getattr(lib, "cuIpcOpenMemHandle_v2", None) or lib.cuIpcOpenMemHandle
        op.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), _Handle, ctypes.c_uint]
        op.restype = ctypes.c_int
        lib.cuIpcCloseMemHandle.argtypes = [ctypes.c_ulonglong]
        lib.cuIpcCloseMemHandle.restype = ctypes.c_int
        vmm = {}
        try:
            imp = lib.cuMemImportFromShareableHandle
            imp.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_void_p, ctypes.c_int]
            imp.restype = ctypes.c_int
            res = lib.cuMemAddressReserve
            res.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t, ctypes.c_size_t,
                            ctypes.c_ulonglong, ctypes.c_ulonglong]
            res.restype = ctypes.c_int
            mp = lib.cuMemMap
            mp.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulonglong, ctypes.c_ulonglong]
            mp.restype = ctypes.c_int
            acc = lib.cuMemSetAccess
            acc.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t, ctypes.POINTER(_AccessDesc), ctypes.c_size_t]
            acc.restype = ctypes.c_int
            unmp = lib.cuMemUnmap
            unmp.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
            unmp.restype = ctypes.c_int
            rel = lib.cuMemRelease
            rel.argtypes = [ctypes.c_ulonglong]
            rel.restype = ctypes.c_int
            afree = lib.cuMemAddressFree
            afree.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
            afree.restype = ctypes.c_int
            gdev = lib.cuCtxGetDevice
            gdev.argtypes = [ctypes.POINTER(ctypes.c_int)]
            gdev.restype = ctypes.c_int
            vmm = {"imp": imp, "res": res, "map": mp, "acc": acc, "unmap": unmp, "rel": rel, "free": afree, "dev": gdev}
        except AttributeError:
            vmm = {}
        _lib = (lib, op, vmm)
        atexit.register(_close_all)
    return _lib


def _close_all():
    if _lib is None:
        return
    lib, _, vmm = _lib
    for entry in list(_opened.values()):
        try:
            if entry[1] == "vmm" and vmm:
                va, _, size_r, h_imp, _ = entry
                vmm["unmap"](va, size_r)
                vmm["rel"](h_imp)
                vmm["free"](va, size_r)
            else:
                lib.cuIpcCloseMemHandle(entry[0])
        except Exception:               # noqa: BLE001  the context may be gone at exit
            pass
    _opened.clear()


def _alive(pid, start_ticks):
    try:
        s = open(f"/proc/{pid}/stat").read()
    except OSError:
        return False
    f = s[s.rindex(")") + 2:].split()
    return (int(f[19]) & 0xffffffff) == start_ticks


def tables(directory=None, uuid=None):
    """What live engines on this machine lend: a list of {"pid", "allocs": {base: {...}}, "ranges": [...]}.
    `uuid` ("GPU-...") keeps only allocations on that card."""
    d = directory or os.environ.get("PAOD_DIR", LEND_DIR_DEFAULT)
    out = []
    for path in sorted(glob.glob(os.path.join(d, "lend-*.tbl"))):
        pid = start = None
        allocs, ranges, ended = {}, [], False
        try:
            lines = open(path, errors="replace").read().split("\n")
        except OSError:
            continue
        for line in lines:
            p = line.split(" ", 10)
            try:
                if p[0] == "P":
                    pid, start = int(p[1]), int(p[2])
                elif p[0] == "A":
                    allocs[int(p[1], 16)] = {"size": int(p[2]), "uuid": p[3], "handle": bytes.fromhex(p[4]), "kind": "ipc"}
                elif p[0] == "V":
                    allocs[int(p[1], 16)] = {"size": int(p[2]), "uuid": p[3], "vmm_pid": int(p[4]),
                                             "sock": os.path.join(d, f"lend-{int(p[4])}.sock"), "kind": "vmm"}
                elif p[0] == "W":
                    maj, mn = (int(x, 16) for x in p[4].split(":"))
                    ranges.append({"base": int(p[1], 16), "off": int(p[2]), "n": int(p[3]), "maj": maj, "min": mn,
                                   "ino": int(p[5]), "file_off": int(p[6]), "fsize": int(p[7]),
                                   "mtime_ns": int(p[8]), "key": int(p[9], 16), "path": p[10]})
                elif p[0] == "D":
                    b, o, n = int(p[1], 16), int(p[2]), int(p[3])
                    ranges = [r for r in ranges if not (r["base"] == b and r["off"] == o and r["n"] == n)]
                elif p[0] == "F":
                    b = int(p[1], 16)
                    allocs.pop(b, None)
                    ranges = [r for r in ranges if r["base"] != b]
                elif p[0] == "X":
                    ended = True
            except (ValueError, IndexError):
                continue                 # a line still being written
        if pid is None or ended or not _alive(pid, start):
            continue
        if uuid:
            allocs = {b: a for b, a in allocs.items() if a["uuid"] == uuid}
        ranges = [r for r in ranges if r["base"] in allocs]
        if ranges:
            out.append({"pid": pid, "path": path, "allocs": allocs, "ranges": ranges})
    return out


def _open(table, base):
    """Map one of the engine's allocations into this process (once); returns (address, is_hw_readonly). VMM memory is
    always mapped read-only; there is no writable mapping of it from this library."""
    al = table["allocs"][base]
    k = (table["pid"], base)
    if k not in _opened:
        _, op, vmm = _driver()
        if al.get("kind") == "vmm":
            if not vmm:
                raise RuntimeError("driver lacks CUDA VMM import functions")
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(al["sock"])
                s.sendall(struct.pack("<Q", base))
                msg, anc, _, _ = s.recvmsg(16, socket.CMSG_SPACE(4))
            finally:
                s.close()
            if len(msg) < 16:
                raise RuntimeError("short response from host VMM lending socket")
            size_r, status, _ = struct.unpack("<Qii", msg)
            fd = -1
            for cmsg_level, cmsg_type, cmsg_data in anc:
                if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS and len(cmsg_data) >= 4:
                    fd = struct.unpack("<i", cmsg_data[:4])[0]
            if status != 0 or fd < 0:
                if fd >= 0:
                    os.close(fd)
                raise RuntimeError(f"host refused VMM export for {base:#x} (status {status})")
            h_imp = ctypes.c_ulonglong(0)
            e = vmm["imp"](ctypes.byref(h_imp), ctypes.c_void_p(fd), 1)   # 1 = POSIX_FILE_DESCRIPTOR
            os.close(fd)
            if e != 0:
                raise RuntimeError(f"cuMemImportFromShareableHandle failed (CUDA error {e})")
            va = ctypes.c_ulonglong(0)
            e = vmm["res"](ctypes.byref(va), size_r, 0, 0, 0)
            if e != 0:
                vmm["rel"](h_imp.value)
                raise RuntimeError(f"cuMemAddressReserve failed (CUDA error {e})")
            e = vmm["map"](va.value, size_r, 0, h_imp.value, 0)
            if e != 0:
                vmm["rel"](h_imp.value)
                vmm["free"](va.value, size_r)
                raise RuntimeError(f"cuMemMap failed (CUDA error {e})")
            dev = ctypes.c_int(0)
            vmm["dev"](ctypes.byref(dev))
            acc = _AccessDesc(1, dev.value, 1)          # location type device; 1 = CU_MEM_ACCESS_FLAGS_PROT_READ
            e = vmm["acc"](va.value, size_r, ctypes.byref(acc), 1)
            if e != 0:
                vmm["unmap"](va.value, size_r)
                vmm["rel"](h_imp.value)
                vmm["free"](va.value, size_r)
                raise RuntimeError(f"cuMemSetAccess(PROT_READ) failed (CUDA error {e})")
            _opened[k] = (va.value, "vmm", size_r, h_imp.value, True)
        else:
            h = _Handle()
            ctypes.memmove(h.reserved, al["handle"], 64)
            ptr = ctypes.c_ulonglong(0)
            e = op(ctypes.byref(ptr), h, 1)             # 1 = lazy peer access
            if e != 0:
                raise RuntimeError(f"the driver did not open the engine's allocation (CUDA error {e}); "
                                   "is this process on the engine's card, with a CUDA context?")
            _opened[k] = (ptr.value, "ipc", al["size"], 0, False)
    entry = _opened[k]
    return entry[0], entry[4]


def _tensor(ptr, typestr, shape, torch_type=None, ro=False):
    import torch
    # Note: torch.as_tensor requires writable flag False in __cuda_array_interface__[data][1]
    # (in __cuda_array_interface__, data=(ptr, read_only_flag), though PyTorch ignores or warns if True;
    # hardware PROT_READ is enforced by the GPU GMMU page tables regardless of Python flags!)
    t = torch.as_tensor(_Mem(ptr, typestr, shape, ro=False), device="cuda")
    return t.view(getattr(torch, torch_type)) if torch_type else t


def _key(first, last, n):
    h = 1469598103934665603
    for b in first + (last if n > 4096 else b""):
        h = ((h ^ b) * 1099511628211) & 0xffffffffffffffff
    return h


def _header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return 8 + n, json.loads(fh.read(n))


def shared_safetensors(path, uuid=None, check=2, directory=None):
    """Tensors of the safetensors file `path` that an engine on this card already holds: ({name: tensor}, stats).

    A tensor is taken only when the engine wrote down the same file (inode, size, modification time), the same offset
    and the same length. `check` > 0: that many 4 KiB samples of each tensor are read back from the card and compared
    with the file (and the engine's fingerprint of the range with the file's); a tensor that fails is left out.
    stats: tensors and bytes shared, tensors and bytes not found, failed checks."""
    import torch
    torch.cuda.init()
    torch.zeros(1, device="cuda")                    # the context exists and is current on this thread
    st = os.stat(path)
    real = os.path.realpath(path)
    base_off, hdr = _header(path)
    idx = {}
    for t in tables(directory, uuid):
        for r in t["ranges"]:
            if r["ino"] == st.st_ino and r["fsize"] == st.st_size and r["mtime_ns"] == st.st_mtime_ns \
                    and (os.path.realpath(r["path"]) == real or (r["maj"], r["min"]) == (os.major(st.st_dev), os.minor(st.st_dev))):
                idx[(r["file_off"], r["n"])] = (t, r)
    out = {}
    stats = {"shared": 0, "shared_bytes": 0, "missing": 0, "missing_bytes": 0, "failed": 0,
             "read_only": 0, "engines": set()}
    fh = open(path, "rb")
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        b, e = info["data_offsets"]
        n = e - b
        hit = idx.get((base_off + b, n))
        if hit is None or info["dtype"] not in _TYPES:
            stats["missing"] += 1
            stats["missing_bytes"] += n
            continue
        t, r = hit
        base_ptr, is_ro = _open(t, r["base"])
        ptr = base_ptr + r["off"]
        ok = True
        if check:
            fh.seek(base_off + b)
            first = fh.read(min(n, 4096))
            fh.seek(base_off + e - min(n, 4096))
            last = fh.read(min(n, 4096))
            ok = _key(first, last, n) == r["key"]
            spots = [0, n - 4096] + [((n // (check + 1)) * (i + 1)) & ~4095 for i in range(max(0, check - 2))]
            for p in spots[:max(check, 1)]:
                if not ok or n < 4096:
                    break
                fh.seek(base_off + b + p)
                ok = _tensor(ptr + p, "|u1", (4096,)).cpu().numpy().tobytes() == fh.read(4096)
        if not ok:
            stats["failed"] += 1
            continue
        ts, tt = _TYPES[info["dtype"]]
        out[name] = _tensor(ptr, ts, info["shape"], tt)
        stats["shared"] += 1
        stats["shared_bytes"] += n
        if is_ro:
            stats["read_only"] += 1
        stats["engines"].add(t["pid"])
    fh.close()
    stats["engines"] = sorted(stats["engines"])
    return out, stats


def dummy(shape, dtype, uuid=None, directory=None):
    """A tensor of this shape and type that lies in an engine's lent memory: its contents are whatever the engine's
    weights look like in that type. Read-only in the GPU's page tables when the engine lends VMM memory."""
    global _next
    import torch
    torch.zeros(1, device="cuda")
    name = str(dtype).replace("torch.", "")
    if name not in _TORCH_TYPES:
        raise ValueError(f"no borrowed tensor of type {dtype}")
    width = int(_TORCH_TYPES[name][2])
    n = width
    for s in shape:
        n *= int(s)
    best = None
    for t in tables(directory, uuid):
        for r in t["ranges"]:
            if r["n"] >= n and (best is None or r["n"] > best[1]["n"]):
                best = (t, r)
    if best is None:
        raise MemoryError(f"no engine on this card lends {n} bytes in one piece")
    t, r = best
    start = _next if _next + n <= r["n"] else 0      # hand out different parts while they fit
    _next = (start + n + 4095) & ~4095
    base_ptr, _ = _open(t, r["base"])
    return _tensor(base_ptr + r["off"] + start, _TORCH_TYPES[name], shape,
                   "bfloat16" if name == "bfloat16" else None)


def is_hw_readonly(tensor):
    """Return True if `tensor`'s device address lies inside a VMM range imported with CU_MEM_ACCESS_FLAGS_PROT_READ."""
    ptr = int(tensor.data_ptr())
    for va, kind, sz, _, ro in _opened.values():
        if kind == "vmm" and ro and va <= ptr < va + sz:
            return True
    return False


def lent_bytes(uuid=None, directory=None):
    """How many bytes engines on this card lend at the moment."""
    return sum(r["n"] for t in tables(directory, uuid) for r in t["ranges"])
