#!/usr/bin/env python3
"""Do libpaod_host.so and libpaod_kvlend.so compose? Run with both preloaded (host first):
  LD_PRELOAD=build/libpaod_host.so:build/libpaod_kvlend.so python3 t_compose.py
Looks cuMemAlloc_v2 up the ways a CUDA runtime does (dlsym, cuGetProcAddress) and says which library's code the
returned addresses point into. Initializes the driver (cuInit) but creates no context."""
import ctypes, ctypes.util, os
cu = ctypes.CDLL("libcuda.so.1")
maps = [l.split() for l in open("/proc/self/maps") if len(l.split()) >= 6]
def where(addr):
    for f in maps:
        lo, hi = (int(x, 16) for x in f[0].split("-"))
        if lo <= addr < hi:
            return os.path.basename(f[5])
    return "?"
libc = ctypes.CDLL(None)
libc.dlsym.restype = ctypes.c_void_p
libc.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
print("dlsym itself resolves into:", where(ctypes.cast(libc.dlsym, ctypes.c_void_p).value))
print("cuInit:", cu.cuInit(0))
NAMES = (b"cuMemAlloc_v2", b"cuMemFree_v2", b"cuLaunchKernel", b"cuGetProcAddress_v2", b"cuMemCreate", b"cuMemMap",
         b"cuMemUnmap", b"cuMemRelease", b"cuMemSetAccess", b"cuMemAddressFree", b"cuMemRetainAllocationHandle",
         b"cuMemExportToShareableHandle", b"cuMemGetAllocationPropertiesFromHandle", b"cuMemAddressReserve")
for name in NAMES:
    print(f"dlsym({name.decode()}) ->", where(libc.dlsym(cu._handle, name)))
# the way vLLM's VMM driver gets them: attributes of ctypes.CDLL("libcuda.so.1")
for name in ("cuMemCreate", "cuMemMap", "cuMemSetAccess", "cuMemUnmap", "cuMemRelease"):
    print(f"ctypes CDLL.{name} ->", where(ctypes.cast(getattr(cu, name), ctypes.c_void_p).value))
gpa = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)(
    libc.dlsym(cu._handle, b"cuGetProcAddress_v2"))
for name in (b"cuMemAlloc", b"cuMemFree", b"cuLaunchKernel", b"cuMemCreate", b"cuMemMap", b"cuMemSetAccess"):
    p = ctypes.c_void_p()
    st = ctypes.c_int(0)
    rc = gpa(name, ctypes.byref(p), 12000, 0, ctypes.cast(ctypes.byref(st), ctypes.c_void_p))
    print(f"cuGetProcAddress({name.decode()}) rc={rc} ->", where(p.value or 0))
