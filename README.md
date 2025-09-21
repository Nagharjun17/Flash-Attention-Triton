# Flash Attention in Triton

This repo contains my custom Flash Attention implementation written in [Triton](https://github.com/openai/triton).  
It includes both forward and backward kernels with causal mask and a small benchmarking script.

---

## Contents
- `flash_attention.py` – Triton kernels + PyTorch `autograd.Function`
- `bench_kernel.py` – compares forward and backward runtime of my Triton kernel vs a plain torch based math baseline
- `My_notes_Flashattn.pdf` – my handwritten notes and derivations of forward/backward pass

---

## Benchmark

Example run:

```bash
python Flash-Attention-Triton/bench_kernel.py --B 4 --H 8 --L 512 --D 64 --causal
```

Output on my RTX GPU:

```
[math]   f+b: 2.757 ms
[triton] f+b: 1.116 ms
Speedup (math / triton): 2.47x
```

---

## Notes
- The kernels were tested with PyTorch 2.3 + Triton 2.1.  
- The `bench_kernel.py` script runs both forward + backward (gradients).  
- My notes (`My_notes_Flashattn.pdf`) contain derivations for the forward and backward pass of flash attention.

---

## Acknowledgment
A huge thanks to this tutorial:  
[Deep Dive into Flash Attention (YouTube)](https://www.youtube.com/watch?v=zy8ChVd_oTM&t=16376s)  

It helped me understand the math and guided me through building the kernels step by step.
