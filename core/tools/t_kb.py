#!/usr/bin/env python3
"""Call KernelBench's own timing function on one operator, exactly as its harness does.
    t_kb.py OP.py [KERNELBENCH_SRC_DIR]
Run it plainly, or through `paod-run` (then the function is swapped for the windowed one at import)."""
import importlib
import json
import os
import sys
import types

op = sys.argv[1]
src = sys.argv[2] if len(sys.argv) > 2 else (os.environ.get("KB_SRC") or sys.exit("give KernelBench's src directory as the second argument or in KB_SRC"))
# KernelBench's package __init__ pulls in LLM client libraries we do not have; import only its timing module
pkg = types.ModuleType("kernelbench")
pkg.__path__ = [os.path.join(src, "kernelbench")]
sys.modules["kernelbench"] = pkg
timing = importlib.import_module("kernelbench.timing")

import torch

ctx = {}
exec(compile(open(op).read(), op, "exec"), ctx)
torch.manual_seed(42); torch.cuda.manual_seed(42)
inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ctx["get_inputs"]()]
torch.manual_seed(42); torch.cuda.manual_seed(42)
init = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ctx["get_init_inputs"]()]
with torch.no_grad():
    model = ctx["Model"](*init).cuda()
    f = timing.get_timing_function("cuda_event")
    times = f(model, inputs, num_warmup=5, num_trials=100, verbose=False)
s = sorted(times)
out = {"op": os.path.basename(op)[:-3], "n": len(s), "median_ms": round((s[49] + s[50]) / 2, 5), "p95_ms": round(s[95], 5),
       "function": f.__module__ + "." + f.__name__}
if "paod_kb" in sys.modules:
    out["paod"] = dict(sys.modules["paod_kb"].last)
print(json.dumps(out))
