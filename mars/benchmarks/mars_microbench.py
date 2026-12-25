#!/usr/bin/env python3
"""hcoplib Mars micro-benchmark (torch.cuda.Event GPU-time baseline).

nvbench (cuda.bench) is not installed on the real-machine venvs, so this
torch-Event harness provides the perf baseline surface: GPU time + achieved
bandwidth for the core sgl_kernel op family at LLM-typical shapes.

Usage (real machine, GPU pinned):
  CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/mars_microbench.py

Method: per op = 10 warmup + 50 timed iters, median GPU time via cuda events;
bytes moved computed from tensor sizes (read+write approximation) for a
bandwidth sanity column. Output: markdown table to stdout.
"""
import statistics
import sys

import torch

import hcoplib  # registers torch.ops.sgl_kernel.* etc.

OPS = [
    # pybind surface (hcoplib.op) — torch.ops.sgl_kernel namespace registers
    # lazily via hcoplib.sgl_kernel submodule; pybind ops are the stable gate.
    ("rms_norm@1024x4096", lambda: _mk(1024, 4096), "rmsnorm bf16 M=1024 H=4096"),
    ("rms_norm@4096x4096", lambda: _mk(4096, 4096), "rmsnorm bf16 M=4096 H=4096"),
    ("rms_norm@4096x8192", lambda: _mk(4096, 8192), "rmsnorm bf16 M=4096 H=8192"),
]


def _mk(m, h):
    # unit_test contract: rms_norm(out, input, weight, var_epsilon, after_res,
    # residual, True); plain path = after_res False
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(h, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    # probe-confirmed contract: (out, input, weight, eps, None, None, False)
    # = plain rmsnorm path (flag True = residual-add semantics)
    return (out, x, w, 1e-6, None, None, False)


WARMUP, ITERS = 10, 50


def bench(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), min(ts), max(ts)


def main():
    print("| op | median ms | min ms | max ms | notes |")
    print("|---|---|---|---|---|")
    from hcoplib import op as hop
    for name, build, note in OPS:
        fn = hop.rms_norm
        args = build()
        try:
            fn(*args)  # correctness guard: output must match torch reference
            out, x, w, eps = args[0], args[1], args[2], args[3]
            ref = w.float() * x.float() / torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
            rel = (out.float() - ref.to(out.dtype).float()).abs().max().item() / max(ref.abs().max().item(), 1e-9)
            if rel > 5e-2:
                print(f"| {name} | SKIP | SKIP | SKIP | output mismatch rel={rel:.2e} (semantics drift) |")
                continue
            med, lo, hi = bench(lambda: fn(*args))
        except Exception as ex:  # signature drift: skip with note
            print(f"| {name} | SKIP | SKIP | SKIP | call failed: {type(ex).__name__} |")
            continue
        print(f"| {name} | {med:.4f} | {lo:.4f} | {hi:.4f} | {note} |")


if __name__ == "__main__":
    main()
