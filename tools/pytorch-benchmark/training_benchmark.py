#!/usr/bin/env python3
"""Isolated PyTorch MLP training-step workload for GoTorch TASK_37 (T37.2).

Same numeric spec as tools/tensorflow-benchmark/tf_benchmark.py workload
"mlp-train-step-batch1": initial weights are generated with NumPy
RandomState(1234) (randn * 0.1, zero biases) and shared verbatim across
frameworks; data and target use the harness pattern
(seed + ((i % 31) - 15) / 32); loss is sum of squares; one plain SGD step
lr=0.01 per timed iteration. Correctness (finite loss/gradients, W1
changes) is verified before timing. Output schema: "pytorch-benchmark/1"
(same format as pytorch_benchmark.py, entries extended with this workload).

NOT part of the GoTorch Go module (same isolation rule as the other
harnesses in this directory).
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

import numpy as np
import torch


def pattern(n, seed):
    idx = np.arange(n, dtype=np.float32)
    return ((idx % 31) - 15) / 32 + np.float32(seed)


def build_step():
    rng = np.random.RandomState(1234)
    w1n = (rng.randn(64, 64) * 0.1).astype(np.float32)
    w2n = (rng.randn(64, 10) * 0.1).astype(np.float32)
    w1 = torch.tensor(w1n, requires_grad=True)
    b1 = torch.zeros(64, requires_grad=True)
    w2 = torch.tensor(w2n, requires_grad=True)
    b2 = torch.zeros(10, requires_grad=True)
    params = [w1, b1, w2, b2]
    x = torch.tensor(pattern(64, 1).reshape(1, 64))
    target = torch.tensor(pattern(10, 3).reshape(1, 10))
    lr = 0.01

    def step():
        for p in params:
            if p.grad is not None:
                p.grad = None
        h = torch.relu(x @ w1 + b1)
        out = torch.relu(h @ w2 + b2)
        loss = torch.sum((out - target) ** 2)
        loss.backward()
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-lr)
        return loss

    def verify():
        before = w1.detach().clone()
        loss = step()
        if not math.isfinite(float(loss.item())):
            raise AssertionError("train loss not finite")
        for p in params:
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise AssertionError("missing/non-finite gradient")
        if float((w1.detach() - before).abs().max().item()) == 0.0:
            raise AssertionError("step did not change W1")

    return step, verify


def calibrate(fn, target_seconds):
    reps = 1
    while True:
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        if time.perf_counter() - start >= target_seconds or reps >= 1_000_000:
            return reps
        reps *= 2


def measure(mode, samples, target_seconds):
    entry = {
        "workload": "mlp-train-step-batch1",
        "mode": mode,
        "status": "ok",
        "error": None,
        "compile_time_s": None,
        "reps_per_sample": None,
        "samples_ns_per_op": None,
        "median_ns_per_op": None,
        "cv_percent": None,
        "equivalence": "spec-matched shared NumPy init/data/target/loss/SGD lr with TensorFlow harness; Go has no identical-init benchmark (partially comparable)",
        "go_equivalent": "BenchmarkMLPRecipeTrain (different workload: full recipe, data collection included)",
    }
    try:
        step, verify = build_step()
        verify()
        if mode == "compile":
            fn = torch.compile(step)
            start = time.perf_counter()
            fn()
            entry["compile_time_s"] = time.perf_counter() - start
        elif mode == "eager":
            fn = step
        else:
            raise ValueError(f"unknown mode {mode}")
        for _ in range(3):
            fn()
        reps = calibrate(fn, target_seconds)
        entry["reps_per_sample"] = reps
        samples_ns = []
        for _ in range(samples):
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            samples_ns.append((time.perf_counter() - start) * 1e9 / reps)
        entry["samples_ns_per_op"] = samples_ns
        median = statistics.median(samples_ns)
        entry["median_ns_per_op"] = median
        entry["cv_percent"] = statistics.pstdev(samples_ns) / median * 100.0 if median > 0 else None
    except Exception as exc:
        entry["status"] = "failed"
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def main():
    parser = argparse.ArgumentParser(description="PyTorch MLP train-step harness (TASK_37 T37.2)")
    parser.add_argument("--output", default="tools/pytorch-benchmark/results-training-t37.json")
    parser.add_argument("--modes", default="eager,compile")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--target-seconds", type=float, default=0.2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    results = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        entry = measure(mode, args.samples, args.target_seconds)
        results.append(entry)
        if entry["status"] == "ok":
            print(f"mlp-train-step-batch1 {mode:8s} median={entry['median_ns_per_op']:>12,.0f} ns/op cv={entry['cv_percent']:.2f}%", flush=True)
        else:
            print(f"mlp-train-step-batch1 {mode:8s} FAILED: {entry['error']}", flush=True)

    doc = {
        "schema": "pytorch-benchmark/1",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "os": platform.platform(),
            "machine": platform.machine(),
        },
        "config": {"samples": args.samples, "target_seconds": args.target_seconds},
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(f"wrote {args.output} ({len(results)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
