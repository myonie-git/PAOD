"""DDP training on synthetic data, for measuring and lending the data-parallel straggler wait.

Options besides the model and batch:
  --duty-file F --duty-period N : rank 0 creates F for N steps, removes it for N steps, ... starting with "off" after the
                                  warm-up (guests ask for windows only while F exists); every switch goes to <out>/duty.txt
                                  as "epoch step on|off"; every step row gets the state.
  --slow-rank R --slow-ms X     : rank R does X ms more matrix work per step, in its forward (a slow card made in software)
  --gc off                      : gc.freeze() + gc.disable() after the set-up (default on, as a real job)
  --len-quant Q                 : gpt_var: sequence lengths rounded up to a multiple of Q (few distinct lengths)
  --prewarm                     : gpt_var: before the warm-up, one step with every length that can occur, longest first
                                  (no step of the run then meets a length for the first time)
  --d/--layers/--heads/--vocab  : model size (default GPT-2 medium: 1024/24/16/50257)
  --slow-bwd-ms X               : the slow rank also does X ms more matrix work in its backward (after the loss)
  --world-check                 : print the device and NCCL version per rank
The model, data and timing are unchanged.

Original description:

Run with torchrun --nproc-per-node=4. Writes <out>/steps_rank{r}.csv and, if the probe is
LD_PRELOADed, <out>/nccl_rank{r}.csv (via dp_probe_flush).

--workload gpt_fixed | gpt_var | resnet50
--step-sync 1 : torch.cuda.synchronize() at the end of every step (per rank, no cross-rank sync)
--step-sync 0 : no per-step sync; step boundaries are host times only (plus CUDA events on stream 0)
"""
import argparse, ctypes, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q = q.view(B, T, self.h, D // self.h).transpose(1, 2)
        k = k.view(B, T, self.h, D // self.h).transpose(1, 2)
        v = v.view(B, T, self.h, D // self.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class GPT(nn.Module):
    def __init__(self, vocab=50257, d=1024, layers=24, heads=16, maxlen=1024):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied, as GPT-2

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="gpt_fixed")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--step-sync", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=100.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duty-file", default="")
    ap.add_argument("--duty-period", type=int, default=30)
    ap.add_argument("--slow-rank", type=int, default=-1)
    ap.add_argument("--slow-ms", type=float, default=0.0)
    ap.add_argument("--gc", default="on")
    ap.add_argument("--len-quant", type=int, default=1)
    ap.add_argument("--prewarm", action="store_true")
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=50257)
    ap.add_argument("--slow-bwd-ms", type=float, default=0.0)
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)

    if a.workload.startswith("gpt"):
        model = GPT(vocab=a.vocab, d=a.d, layers=a.layers, heads=a.heads).to(dev)
    else:
        import torchvision
        model = torchvision.models.resnet50().to(dev)
        model = model.to(memory_format=torch.channels_last)
    nparam = sum(p.numel() for p in model.parameters())
    ddp = DDP(model, device_ids=[lr])
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4, fused=True)
    rng = np.random.default_rng(1000 + rank)  # different seed per rank
    oracle = os.environ.get("ORACLE_SLOWEST") == "1" and a.workload == "gpt_var"
    rngs = [np.random.default_rng(1000 + r) for r in range(world)] if oracle else None   # every rank's draws, for the oracle

    def make_batch():
        if a.workload == "gpt_fixed":
            T = a.seq
        elif a.workload == "gpt_var":
            T = int(np.clip(rng.lognormal(mean=math.log(256), sigma=0.6), 64, 1024))
            if a.len_quant > 1:
                T = min(1024, -(-T // a.len_quant) * a.len_quant)
        else:
            T = 224
        if a.workload.startswith("gpt"):
            x = torch.randint(0, a.vocab, (a.batch, T + 1), device=dev)
            return T, (x[:, :-1], x[:, 1:])
        x = torch.randn(a.batch, 3, 224, 224, device=dev).to(memory_format=torch.channels_last)
        y = torch.randint(0, 1000, (a.batch,), device=dev)
        return T, (x, y)

    slow_fn = None
    if rank == a.slow_rank and a.slow_ms > 0:
        sa = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        sb = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        for _ in range(10):                      # cuBLAS set-up and clocks first, else the first calls make `per` far too long
            torch.matmul(sa, sb)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(20):
            torch.matmul(sa, sb)
        ev1.record(); torch.cuda.synchronize()
        per = ev0.elapsed_time(ev1) / 20
        reps = max(1, int(round(a.slow_ms / per)))
        print(f"[rank{rank}] slow: {reps} matmuls of {per:.3f} ms per step", flush=True)

        def slow_fn():
            for _ in range(reps):
                torch.matmul(sa, sb)
        reps_b = int(round(a.slow_bwd_ms / per))

        def slow_bwd(grad):                       # runs when the backward starts: more work on this card's compute stream
            for _ in range(reps_b):
                torch.matmul(sa, sb)
            return grad
    if a.gc == "off":
        import gc
        gc.collect(); gc.freeze(); gc.disable()
    duty_on = False
    if rank == 0 and a.duty_file and os.path.exists(a.duty_file):
        os.remove(a.duty_file)
    duty_log = open(os.path.join(a.out, "duty.txt"), "a") if (rank == 0 and a.duty_file) else None
    if a.prewarm and a.workload == "gpt_var":
        q = max(1, a.len_quant)
        lens = sorted({min(1024, -(-t // q) * q) for t in range(64, 1025)}, reverse=True)
        for T in lens:
            x = torch.randint(0, a.vocab, (a.batch, T + 1), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(x[:, :-1])
                loss = F.cross_entropy(out.float().view(-1, out.shape[-1]), x[:, 1:].reshape(-1))
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"[rank{rank}] prewarm: {len(lens)} lengths", flush=True)
    rows = []
    total = a.warmup + a.steps
    t_begin = time.monotonic()
    torch.cuda.synchronize()
    for it in range(total):
        if duty_log is not None and it >= a.warmup and (it - a.warmup) % a.duty_period == 0:
            want = ((it - a.warmup) // a.duty_period) % 2 == 1
            if want != duty_on or it == a.warmup:
                if want:
                    open(a.duty_file, "w").close()
                elif os.path.exists(a.duty_file):
                    os.remove(a.duty_file)
                duty_on = want
                duty_log.write(f"{time.time():.6f} {it} {'on' if want else 'off'}\n"); duty_log.flush()
        if oracle:   # diagnostic: the rank with the longest sequence of this step tells the library not to hold
            Ts = [int(np.clip(g.lognormal(mean=math.log(256), sigma=0.6), 64, 1024)) for g in rngs]
            os.environ["PP2_NOHOLD"] = "1" if Ts[rank] == max(Ts) else "0"
        T, (x, y) = make_batch()
        if a.step_sync:
            torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.monotonic_ns()
        e0.record()
        if slow_fn is not None:
            slow_fn()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = ddp(x)
            if a.workload.startswith("gpt"):
                loss = F.cross_entropy(out.float().view(-1, out.shape[-1]), y.reshape(-1))
            else:
                loss = F.cross_entropy(out.float(), y)
        if slow_fn is not None and a.slow_bwd_ms > 0:
            loss.register_hook(slow_bwd)
        t_fwd = time.monotonic_ns()
        loss.backward()
        t_bwd = time.monotonic_ns()
        opt.step()
        opt.zero_grad(set_to_none=True)
        e1.record()
        if a.step_sync:
            torch.cuda.synchronize()
        t1 = time.monotonic_ns()
        rows.append((it, T, t0, t_fwd, t_bwd, t1, e0, e1, int(duty_on) if rank == 0 else -1))
        if time.monotonic() - t_begin > a.max_seconds:
            print(f"[rank{rank}] stopping early at step {it} (time limit)", flush=True)
            break
    torch.cuda.synchronize()
    with open(os.path.join(a.out, f"steps_rank{rank}.csv"), "w") as f:
        f.write("step,seqlen,t_start,t_fwd_issued,t_bwd_issued,t_end,gpu_step_ms,duty\n")
        for (it, T, t0, tf, tb, t1, e0, e1, du) in rows:
            f.write(f"{it},{T},{t0},{tf},{tb},{t1},{e0.elapsed_time(e1):.4f},{du}\n")
    if duty_log is not None:
        if os.path.exists(a.duty_file):
            os.remove(a.duty_file)
        duty_log.write(f"{time.time():.6f} {len(rows)} end\n"); duty_log.close()
    try:
        lib = ctypes.CDLL(None)
        fl = lib.dp_probe_flush
        fl.argtypes = [ctypes.c_char_p]; fl.restype = ctypes.c_long
        n = fl(os.path.join(a.out, f"nccl_rank{rank}.csv").encode())
        print(f"[rank{rank}] probe flushed {n} records", flush=True)
    except AttributeError:
        pass
    if rank == 0:
        st = [ (r[5] - r[2]) / 1e6 for r in rows[a.warmup:] ]
        print(f"params={nparam/1e6:.1f}M steps={len(st)} step_ms median={np.median(st):.1f} "
              f"p90={np.percentile(st,90):.1f} mem_max={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
