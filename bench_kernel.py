import time, math, argparse
import torch
import torch.nn.functional as F

from flash_attention import TritonAttention

def make_inputs(B,H,L,D, dtype=torch.float16, device="cuda"):
    q = torch.randn(B,H,L,D, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(B,H,L,D, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(B,H,L,D, device=device, dtype=dtype, requires_grad=True)
    do = torch.randn_like(q)
    scale = 1.0 / math.sqrt(D)
    return q,k,v,do,scale

def attn_math(q,k,v, causal, scale):
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        L = q.size(-2)
        mask = torch.ones(L, L, device=q.device, dtype=torch.bool).tril_()
        scores = scores.masked_fill(~mask, float("-inf"))
    p = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    o = torch.matmul(p, v)
    return o

def time_ms(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = 0.0
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        t += (t1 - t0)
    return (t * 1000.0) / iters

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--H", type=int, default=8)
    p.add_argument("--L", type=int, default=512)
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--causal", action="store_true")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    q,k,v,do,scale = make_inputs(args.B,args.H,args.L,args.D)

    def fb_math():
        for t in (q,k,v):
            if t.grad is not None: t.grad.zero_()
        o = attn_math(q,k,v, args.causal, scale)
        o.backward(do, retain_graph=True)

    math_ms = time_ms(fb_math, args.iters, args.warmup)
    print(f"[math]   f+b: {math_ms:.3f} ms")

    def fb_triton():
        for t in (q,k,v):
            if t.grad is not None: t.grad.zero_()
        o = TritonAttention.apply(q,k,v, args.causal, scale)
        o.backward(do, retain_graph=True)

    triton_ms = time_ms(fb_triton, args.iters, args.warmup)
    print(f"[triton] f+b: {triton_ms:.3f} ms")
    print(f"Speedup (math / triton): {math_ms / triton_ms:.2f}x")

if __name__ == "__main__":
    main()
