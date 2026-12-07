#!/usr/bin/env python3
"""Isolated PyTorch CPU comparison harness for GoTorch TASK_12 (T12.5).

This script is NOT part of the GoTorch Go module: the Go build never
imports it, and PyTorch is a runtime-only, locally installed optional
dependency (see README.md in this directory for pinning and license
notes). It measures the same shapes/dtypes as selected Go benchmarks
(named per workload) on the same host, in eager and torch.compile modes,
with correctness verified before timing. Results are written as JSON
(schema "pytorch-benchmark/1"); failed workloads are recorded with
status "failed" instead of aborting the run.
"""

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F


def pattern(n, seed):
    """Deterministic values mirroring the Go benchmarkArgument pattern:
    seed + ((i % 31) - 15) / 32, stored as float32."""
    idx = torch.arange(n, dtype=torch.float32)
    return (idx % 31 - 15) / 32 + float(seed)


def check_close(name, got, want, atol):
    diff = (got.double() - want.double()).abs().max().item()
    if not (math.isfinite(diff) and diff <= atol):
        raise AssertionError(f"{name}: max abs diff {diff} exceeds {atol}")


# --------------------------------------------------------------------------
# Workloads. Each builder returns (fn, verify, equivalence, go_equivalent).
# verify() runs once before timing and raises on mismatch.
# --------------------------------------------------------------------------

def build_add():
    a = pattern(65536, 1)
    b = pattern(65536, 2)

    def verify():
        check_close("add", a + b, a.double() + b.double(), 1e-6)

    return (lambda: a + b), verify, "exact", "BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536"


def build_relu():
    a = pattern(65536, 0)

    def verify():
        if not torch.equal(torch.relu(a), torch.clamp(a, min=0)):
            raise AssertionError("relu mismatch")

    return (lambda: torch.relu(a)), verify, "exact", "BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536"


def build_sum():
    a = pattern(1048576, 1)

    def verify():
        got = a.sum().item()
        want = a.double().sum().item()
        if abs(got - want) > 1e-2 + 1e-4 * abs(want):
            raise AssertionError(f"sum: got {got} want {want}")

    return (lambda: a.sum()), verify, "exact", "BenchmarkCPUReduction/sum/float32/n=1048576"


def build_matmul(n):
    a = pattern(n * n, 1).view(n, n)
    b = pattern(n * n, 2).view(n, n)

    def verify():
        check_close(f"matmul{n}", a @ b, a.double() @ b.double(), 1e-3)

    go = f"BenchmarkCPUMatMulReference/float32/contiguous/n={n} (n=256: BenchmarkCPUComparativeMatMul sizes)"
    return (lambda: a @ b), verify, "exact", go


def build_mlp():
    torch.manual_seed(1234)
    model = nn.Sequential(
        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10), nn.ReLU()
    )
    x = pattern(64, 1).view(1, 64)

    def verify():
        with torch.no_grad():
            got = model(x)
            h = torch.relu(x @ model[0].weight.t() + model[0].bias)
            want = torch.relu(h @ model[2].weight.t() + model[2].bias)
        check_close("mlp", got, want, 1e-5)

    return (lambda: model(x)), verify, "exact", "BenchmarkCPUModelLevel/mlp-small/batch=1/mixed"


class TinyGPTBlock(nn.Module):
    def __init__(self, hidden, heads, kv_heads, intermediate):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.ln1 = nn.LayerNorm(hidden)
        self.q = nn.Linear(hidden, heads * self.head_dim, bias=False)
        self.k = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(hidden, kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, intermediate)
        self.fc2 = nn.Linear(intermediate, hidden)

    def forward(self, x):
        h = self.ln1(x)
        bsz, seq, _ = h.shape
        q = self.q(h).view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(bsz, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        group = self.heads // self.kv_heads
        if group > 1:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(att.transpose(1, 2).reshape(bsz, seq, -1))
        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab, hidden, layers, heads, kv_heads, intermediate, max_seq):
        super().__init__()
        self.tok = nn.Embedding(vocab, hidden)
        self.pos = nn.Embedding(max_seq, hidden)
        self.blocks = nn.ModuleList(
            [TinyGPTBlock(hidden, heads, kv_heads, intermediate) for _ in range(layers)]
        )
        self.ln = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, tokens):
        seq = tokens.shape[1]
        x = self.tok(tokens) + self.pos(torch.arange(seq, device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln(x))


def build_decoder():
    torch.manual_seed(1234)
    model = TinyGPT(
        vocab=512, hidden=256, layers=4, heads=8, kv_heads=4,
        intermediate=1024, max_seq=512,
    )
    model.eval()
    ids = (torch.arange(64) * 7) % 512
    tokens = ids.view(1, 64)

    def verify():
        with torch.no_grad():
            out = model(tokens)
        if tuple(out.shape) != (1, 64, 512):
            raise AssertionError(f"decoder output shape {tuple(out.shape)}")
        if out.dtype != torch.float32 or not torch.isfinite(out).all():
            raise AssertionError("decoder output not finite float32")

    return (lambda: model(tokens)), verify, "shape-equivalent-approximate", "BenchmarkDecoderOnlyPrefill/Seq64 (benchModel dims)"


WORKLOADS = {
    "elementwise-add-n65536": build_add,
    "elementwise-relu-n65536": build_relu,
    "reduction-sum-n1048576": build_sum,
    "matmul-n64": lambda: build_matmul(64),
    "matmul-n256": lambda: build_matmul(256),
    "mlp-forward-batch1": build_mlp,
    "decoder-forward-seq64": build_decoder,
}


def time_samples(fn, samples, target_seconds):
    """Adaptive reps to reach target_seconds per sample, then collect
    raw per-op durations (ns). Returns (samples_ns, reps)."""
    reps = 1
    while True:
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        elapsed = time.perf_counter() - start
        if elapsed >= target_seconds or reps >= 100000:
            break
        scale = target_seconds / max(elapsed, 1e-9)
        reps = min(100000, max(reps + 1, int(reps * scale)))
    out = []
    for _ in range(samples):
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        out.append((time.perf_counter() - start) / reps * 1e9)
    return out, reps


def measure_workload(name, builder, mode, samples, target_seconds):
    entry = {
        "workload": name,
        "mode": mode,
        "status": "failed",
        "error": None,
        "compile_time_s": None,
        "reps_per_sample": None,
        "samples_ns_per_op": [],
        "median_ns_per_op": None,
        "cv_percent": None,
    }
    try:
        fn, verify, equivalence, go_equivalent = builder()
        entry["equivalence"] = equivalence
        entry["go_equivalent"] = go_equivalent
        with torch.no_grad():
            verify()
        if mode == "compile":
            compiled = torch.compile(fn)
            start = time.perf_counter()
            with torch.no_grad():
                compiled()
            entry["compile_time_s"] = time.perf_counter() - start
            fn = compiled
        with torch.no_grad():
            for _ in range(10):
                fn()
            sample_ns, reps = time_samples(fn, samples, target_seconds)
        entry["reps_per_sample"] = reps
        entry["samples_ns_per_op"] = sample_ns
        entry["median_ns_per_op"] = statistics.median(sample_ns)
        mean = statistics.fmean(sample_ns)
        entry["cv_percent"] = (statistics.pstdev(sample_ns) / mean * 100) if mean > 0 and len(sample_ns) > 1 else 0.0
        entry["status"] = "ok"
    except Exception as exc:  # record failed/unsupported cases, keep going
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def main():
    parser = argparse.ArgumentParser(description="PyTorch CPU comparison harness (T12.5)")
    parser.add_argument("--output", default="results.json")
    parser.add_argument("--modes", default="eager,compile")
    parser.add_argument("--workloads", default="all")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--target-seconds", type=float, default=0.2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.workloads == "all":
        names = list(WORKLOADS)
    else:
        names = [w.strip() for w in args.workloads.split(",") if w.strip()]
        unknown = [w for w in names if w not in WORKLOADS]
        if unknown:
            parser.error(f"unknown workloads: {unknown}")

    try:
        interop_threads = torch.get_num_interop_threads()
    except RuntimeError:
        interop_threads = None
    environment = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "os": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "interop_threads": interop_threads,
        "cuda_available": torch.cuda.is_available(),
    }

    results = []
    for name in names:
        for mode in modes:
            entry = measure_workload(name, WORKLOADS[name], mode, args.samples, args.target_seconds)
            results.append(entry)
            if entry["status"] == "ok":
                print(f"{name:28s} {mode:8s} median={entry['median_ns_per_op']:>14,.0f} ns/op cv={entry['cv_percent']:.2f}%")
            else:
                print(f"{name:28s} {mode:8s} FAILED: {entry['error']}")

    document = {
        "schema": "pytorch-benchmark/1",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "config": {
            "modes": modes,
            "workloads": names,
            "threads": args.threads,
            "samples": args.samples,
            "target_seconds_per_sample": args.target_seconds,
        },
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(document, fh, indent=2)
    print(f"wrote {args.output} ({len(results)} entries)")


if __name__ == "__main__":
    main()
