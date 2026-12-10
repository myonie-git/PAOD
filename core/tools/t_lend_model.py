#!/usr/bin/env python3
"""t_lend_model.py MODEL_DIR [--private]: load a model next to an engine that serves the same model, a few steps of it.

Default: the weights are taken from the engine's memory (paod_lend.shared_safetensors); only what the engine does
not lend is loaded from the files. --private: an ordinary load of a copy of its own (the reference; needs the memory).
Prints the load time, what the card's memory did, how much memory this process allocated itself, and a few greedily
generated tokens with a fingerprint of the last logits, to compare the two ways.
"""
import glob
import hashlib
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
d = sys.argv[1]
private = "--private" in sys.argv


def used_mb():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / (1 << 20))


torch.zeros(1, device="cuda")
before = used_mb()
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

t0 = time.monotonic()
if private:
    model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16).to("cuda")
    note = "a copy of its own"
else:
    import paod_lend
    from safetensors import safe_open
    try:
        from transformers.initialization import no_init_weights
    except ImportError:                              # older transformers
        from transformers.modeling_utils import no_init_weights

    cfg = AutoConfig.from_pretrained(d)
    saved = (torch.nn.Linear.reset_parameters, torch.nn.Embedding.reset_parameters)
    torch.nn.Linear.reset_parameters = lambda self: None        # the skeleton's weights are never used: do not fill them
    torch.nn.Embedding.reset_parameters = lambda self: None
    try:
        with no_init_weights():
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    finally:
        torch.nn.Linear.reset_parameters, torch.nn.Embedding.reset_parameters = saved
    sd, n_sh, b_sh, n_own, b_own = {}, 0, 0, 0, 0
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        sh, st = paod_lend.shared_safetensors(f)
        sd.update(sh)
        n_sh += st["shared"]
        b_sh += st["shared_bytes"]
        with safe_open(f, framework="pt") as so:
            for k in so.keys():
                if k not in sd:
                    sd[k] = so.get_tensor(k).to("cuda")
                    n_own += 1
                    b_own += sd[k].numel() * sd[k].element_size()
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    model.to("cuda")
    note = (f"{n_sh} tensors ({b_sh / 2**30:.2f} GiB) from the engine's memory, {n_own} ({b_own / 2**20:.1f} MiB) loaded; "
            f"missing {len(missing)}, unexpected {len(unexpected)}")
model.eval()
torch.cuda.synchronize()
t_load = time.monotonic() - t0
print(f"load: {t_load:.1f} s, {note}")
print(f"card memory: {before} MiB before, {used_mb()} MiB after loading; this process allocated {torch.cuda.memory_allocated() >> 20} MiB itself")
tok = AutoTokenizer.from_pretrained(d)
ids = tok("The three primary colours are", return_tensors="pt").input_ids.to("cuda")
t0 = time.monotonic()
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
    logits = model(out).logits[0, -1].float()
torch.cuda.synchronize()
print(f"12 tokens in {time.monotonic() - t0:.2f} s: {tok.decode(out[0, ids.shape[1]:])!r}")
print(f"token ids {out[0, ids.shape[1]:].tolist()}; last logits: sha1 {hashlib.sha1(logits.cpu().numpy().tobytes()).hexdigest()[:12]}, "
      f"max {logits.max().item():.4f}, sum {logits.double().sum().item():.3f}")
print(f"card memory at the end: {used_mb()} MiB; peak allocated by this process {torch.cuda.max_memory_allocated() >> 20} MiB")
