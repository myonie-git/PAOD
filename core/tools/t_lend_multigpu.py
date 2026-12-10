#!/usr/bin/env python3
"""t_lend_multigpu.py CARD_A CARD_B: does lending leave a multi-GPU service's memory usable for CUDA IPC?

In VMM mode (PAOD_LEND=1) the host library answers large allocations with virtual-memory allocations, on which legacy
CUDA IPC (cuIpcGetMemHandle) does not work; the workers of a multi-GPU service use it between them (vLLM's custom
all-reduce, NCCL's P2P transport). The library keeps VMM mode for a process that sees one GPU and falls back to exporting
the allocations as they are when it sees more. For each case a process with the host library and PAOD_LEND=1 allocates
64 MiB on its first GPU (nothing is ever placed on the second) and reports:
  ipc_capable   CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE of the allocation
  ipc_handle    whether cudaIpcGetMemHandle succeeds on it (torch: UntypedStorage._share_cuda_())
  message       the library's line about the fallback, if any
Expected: one GPU visible -> VMM (not IPC capable, no handle); two GPUs visible -> IPC capable, handle, the message.
Cards must be idle; the second card is only counted by the driver, no context or memory is created on it."""
import json
import os
import subprocess
import sys
import tempfile

CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r"""
import ctypes, json, torch
x = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
cuda = ctypes.CDLL("libcuda.so.1")
def attr(a):
    v = ctypes.c_uint64(0)
    e = cuda.cuPointerGetAttribute(ctypes.byref(v), a, ctypes.c_uint64(x.data_ptr()))
    return v.value if e == 0 else f"error {e}"
out = {"devices": torch.cuda.device_count(), "ipc_capable": attr(10), "allowed_handle_types": attr(14)}
try:
    x.untyped_storage()._share_cuda_()
    out["ipc_handle"] = True
except Exception as e:
    out["ipc_handle"] = False
    out["ipc_err"] = str(e).splitlines()[0][:120]
print(json.dumps(out))
"""


def run(cards):
    d = tempfile.mkdtemp(prefix="tlm-", dir="/dev/shm")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, cards)), PAOD_DIR=d,
               LD_PRELOAD=os.path.join(CORE, "build/libpaod_host.so"), PAOD_LEND="1")
    p = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=120)
    subprocess.run(["rm", "-rf", d])
    if p.returncode != 0:
        return {"err": p.stderr[-400:]}
    r = json.loads(p.stdout.strip().splitlines()[-1])
    r["message"] = [l[:200] for l in p.stderr.splitlines() if "lending:" in l]
    return r


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    one, two = run([a]), run([a, b])
    print("one GPU visible :", json.dumps(one))
    print("two GPUs visible:", json.dumps(two))
    ok = (one.get("ipc_capable") == 0 and one.get("ipc_handle") is False and not one.get("message")
          and two.get("devices") == 2 and two.get("ipc_capable") == 1 and two.get("ipc_handle") is True and two.get("message"))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
