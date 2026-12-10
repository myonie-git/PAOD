#!/usr/bin/env python3
"""A plain single-card PyTorch training that pauses now and then (as for a checkpoint): the resident job of the
training-side lending test. It knows nothing of PAOD.
  train_job.py OUT.jsonl CYCLES STEPS PAUSES_S [TOKENS] [HIDDEN] [LAYERS]
PAUSES_S: comma-separated pause lengths, used in turn after every STEPS steps (CPU work: the model is saved to host
memory, then the job sleeps the rest). One JSON line per step and per pause."""
import json
import sys
import time

import torch

out, cycles, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pauses = [float(x) for x in sys.argv[4].split(",")]
tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 49152
hidden = int(sys.argv[6]) if len(sys.argv) > 6 else 8192
layers = int(sys.argv[7]) if len(sys.argv) > 7 else 16
torch.manual_seed(0)
dev = torch.device("cuda")
model = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Linear(hidden, hidden, bias=False), torch.nn.GELU())
                              for _ in range(layers)]).to(dev, torch.bfloat16)
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
f = open(out, "w")


def rec(d):
    d["t"] = round(time.time(), 4)
    f.write(json.dumps(d) + "\n")
    f.flush()


x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16)
for cyc in range(cycles):
    for i in range(steps):
        t0 = time.perf_counter()
        y = model(x)
        loss = y.float().pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        rec({"ev": "step", "cycle": cyc, "i": i, "ms": round((time.perf_counter() - t0) * 1e3, 2),
             "reserved_mib": torch.cuda.memory_reserved() >> 20, "loss": round(loss.item(), 6)})
    if cyc == cycles - 1:
        break
    p = pauses[cyc % len(pauses)]
    t0 = time.time()
    rec({"ev": "pause", "cycle": cyc, "len_s": p, "reserved_mib": torch.cuda.memory_reserved() >> 20})
    state = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}       # the "checkpoint"
    del state
    time.sleep(max(0.0, p - (time.time() - t0)))
    rec({"ev": "resume", "cycle": cyc, "paused_s": round(time.time() - t0, 3), "reserved_mib": torch.cuda.memory_reserved() >> 20})
rec({"ev": "done", "max_reserved_mib": torch.cuda.max_memory_reserved() >> 20})
f.close()
