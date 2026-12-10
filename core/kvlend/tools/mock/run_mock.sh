#!/bin/bash
# Build the mock driver and libpaod_kvlend.so (from ../../kvlend_host.c) in a temporary directory and run the
# bookkeeping tests (refill that cannot get memory, overlapping holes, freeing a region with holes, a full region
# table, a long hole refilled from a thread without a context, batch refill, the engine's own virtual-memory calls),
# with 2 and 8 MiB chunks. Needs gcc and python3; no GPU.
set -eu
H="$(cd "$(dirname "$0")" && pwd)"; T=$(mktemp -d)
gcc -shared -fPIC -O2 -Wall -Wl,-soname,libcuda.so.1 "$H/mock_cuda.c" -o "$T/libcuda.so.1"
gcc -shared -fPIC -O2 -Wall -Wno-nonnull-compare -fvisibility=hidden -Wl,--version-script="$H/../../kvlend.map" "$H/../../kvlend_host.c" -o "$T/libkvlend.so" -ldl -lpthread
cp "$H/test_mock.py" "$T/"
mkdir -p "$T/kvlend-adapter" && echo "# test stand-in" > "$T/kvlend-adapter/sitecustomize.py"   # for node_python
python3 "$T/test_mock.py"; rc=$?
rm -rf "$T"
exit $rc
