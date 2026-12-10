#!/usr/bin/env python3
"""t_train_host.py MODEL_DIR SECONDS PROGRESS_FILE [BATCH SEQ]: a real long job that is not a service.

LoRA fine-tuning of a causal language model: the base weights are frozen, rank-16 adapters on the query and value
projections of every layer are trained with AdamW on batches of random tokens (BATCH x SEQ, default 2 x 256). What
matters here is the shape of the work (forward, backward through the whole model, optimizer step), not what is
learnt. After every optimizer step one line "time step loss" is appended to PROGRESS_FILE, so that the number of
steps done in any interval can be counted from outside. Prints "ready" once three steps are done.
"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM

d, secs, prog = sys.argv[1], float(sys.argv[2]), sys.argv[3]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2
T = int(sys.argv[5]) if len(sys.argv) > 5 else 256


class LoRA(torch.nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.a = torch.nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        y = self.base(x)
        z = torch.nn.functional.linear(torch.nn.functional.linear(x.float(), self.a), self.b)
        return y + (z * self.scale).to(y.dtype)


model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16).cuda()
model.requires_grad_(False)
params = []
for layer in model.model.layers:
    for name in ("q_proj", "v_proj"):
        m = LoRA(getattr(layer.self_attn, name)).cuda()
        setattr(layer.self_attn, name, m)
        params += [m.a, m.b]
opt = torch.optim.AdamW(params, lr=1e-4)
model.train()
vocab = model.config.vocab_size
g = torch.Generator(device="cuda").manual_seed(0)
out = open(prog, "a", buffering=1)
t_end = time.time() + secs
step = 0
while time.time() < t_end:
    ids = torch.randint(0, vocab, (B, T), device="cuda", generator=g)
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    step += 1
    out.write(f"{time.time():.4f} {step} {loss.item():.4f}\n")
    if step == 3:
        free, total = torch.cuda.mem_get_info()
        print(f"ready: {sum(p.numel() for p in params) / 1e6:.1f} M trainable parameters, batch {B} x {T}, "
              f"{(total - free) >> 20} MiB of the card in use", flush=True)
print(f"done: {step} steps", flush=True)
