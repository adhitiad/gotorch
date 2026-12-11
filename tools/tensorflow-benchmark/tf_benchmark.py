#!/usr/bin/env python3
"""Isolated TensorFlow CPU comparison harness for GoTorch TASK_37 (T37.2).

This script is NOT part of the GoTorch Go module: the Go build never imports
it, and TensorFlow is a runtime-only, locally installed optional dependency
(see README.md in this directory for pinning and license notes). It measures
the same shapes/dtypes as the retained PyTorch harness
(tools/pytorch-benchmark/pytorch_benchmark.py) and the selected Go benchmarks
(named per workload) on the same host, in eager and tf.function graph modes,
with correctness verified against a NumPy float64 reference before timing.
Results are written as JSON (schema "tensorflow-benchmark/1"); failed
workloads are recorded with status "failed" instead of aborting the run.

Thread budget: --threads must be decided before TensorFlow initializes its
runtime, so this script reads it from argv (or TF_NUM_INTRAOP_THREADS) and
sets the environment before importing tensorflow.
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


def _preimport_thread_env():
    threads = None
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            threads = argv[i + 1]
        elif a.startswith("--threads="):
            threads = a.split("=", 1)[1]
    env_threads = os.environ.get("TF_NUM_INTRAOP_THREADS")
    chosen = threads or env_threads or "1"
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", chosen)
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    return int(chosen)


THREADS = _preimport_thread_env()

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402


def pattern(n, seed):
    """Deterministic values mirroring the Go/PyTorch harness pattern:
    seed + ((i % 31) - 15) / 32, stored as float32."""
    idx = np.arange(n, dtype=np.float32)
    return ((idx % 31) - 15) / 32 + np.float32(seed)


def check_close(name, got, want, atol):
    diff = float(np.max(np.abs(np.asarray(got, dtype=np.float64) - np.asarray(want, dtype=np.float64))))
    if not (math.isfinite(diff) and diff <= atol):
        raise AssertionError(f"{name}: max abs diff {diff} exceeds {atol}")


def build_add():
    a_np, b_np = pattern(65536, 1), pattern(65536, 2)
    a, b = tf.constant(a_np), tf.constant(b_np)

    def verify():
        check_close("add", (a + b).numpy(), a_np.astype(np.float64) + b_np.astype(np.float64), 1e-6)

    return (lambda: a + b), verify, "float32 tolerance vs float64 reference", "BenchmarkCPUElementwise/purego-reference/add/float32/contiguous/n=65536"


def build_relu():
    a_np = pattern(65536, 0)
    a = tf.constant(a_np)

    def verify():
        check_close("relu", tf.nn.relu(a).numpy(), np.maximum(a_np.astype(np.float64), 0), 1e-6)

    return (lambda: tf.nn.relu(a)), verify, "float32 tolerance vs float64 reference", "BenchmarkCPUElementwiseUnary/purego-reference/relu/float32/contiguous/n=65536"


def build_sum():
    a_np = pattern(1048576, 1)
    a = tf.constant(a_np)

    def verify():
        got = float(tf.reduce_sum(a).numpy())
        want = float(a_np.astype(np.float64).sum())
        if abs(got - want) > 1e-2 + 1e-4 * abs(want):
            raise AssertionError(f"sum: got {got} want {want}")

    return (lambda: tf.reduce_sum(a)), verify, "float32 tolerance vs float64 reference", "BenchmarkCPUReduction/sum/float32/n=1048576"


def build_matmul(n):
    a_np = pattern(n * n, 1).reshape(n, n)
    b_np = pattern(n * n, 2).reshape(n, n)
    a, b = tf.constant(a_np), tf.constant(b_np)

    def verify():
        check_close(f"matmul{n}", tf.matmul(a, b).numpy(), a_np.astype(np.float64) @ b_np.astype(np.float64), 1e-3)

    go = f"BenchmarkCPUMatMulReference/float32/contiguous/n={n} (n=256: BenchmarkCPUComparativeMatMul sizes)"
    return (lambda: tf.matmul(a, b)), verify, "float32 tolerance vs float64 reference", go


def _mlp_weights():
    rng = np.random.RandomState(1234)
    w1 = (rng.randn(64, 64) * 0.1).astype(np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    w2 = (rng.randn(64, 10) * 0.1).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)
    return w1, b1, w2, b2


def build_mlp():
    w1n, b1n, w2n, b2n = _mlp_weights()
    x_np = pattern(64, 1).reshape(1, 64)
    w1, b1 = tf.Variable(w1n), tf.Variable(b1n)
    w2, b2 = tf.Variable(w2n), tf.Variable(b2n)
    x = tf.constant(x_np)

    def forward():
        h = tf.nn.relu(tf.matmul(x, w1) + b1)
        return tf.nn.relu(tf.matmul(h, w2) + b2)

    def verify():
        h = np.maximum(x_np.astype(np.float64) @ w1n.astype(np.float64) + b1n.astype(np.float64), 0)
        want = np.maximum(h @ w2n.astype(np.float64) + b2n.astype(np.float64), 0)
        check_close("mlp", forward().numpy(), want, 1e-5)

    return forward, verify, "float32 tolerance vs float64 reference", "BenchmarkCPUModelLevel/mlp-small/batch=1/mixed"


def build_mlp_train_step():
    """One forward+backward+SGD step on the same MLP spec (W2 training).

    Loss is sum of squares against a fixed float32 target; the step uses
    plain SGD lr=0.01 applied in-place by the caller-visible variables.
    Verification checks finite gradients and that one step changes W1.
    """
    w1n, b1n, w2n, b2n = _mlp_weights()
    x_np = pattern(64, 1).reshape(1, 64)
    target_np = pattern(10, 3).reshape(1, 10)
    w1 = tf.Variable(w1n)
    b1 = tf.Variable(b1n)
    w2 = tf.Variable(w2n)
    b2 = tf.Variable(b2n)
    variables = [w1, b1, w2, b2]
    x = tf.constant(x_np)
    target = tf.constant(target_np)
    lr = 0.01

    def step():
        with tf.GradientTape() as tape:
            h = tf.nn.relu(tf.matmul(x, w1) + b1)
            out = tf.nn.relu(tf.matmul(h, w2) + b2)
            loss = tf.reduce_sum(tf.square(out - target))
        grads = tape.gradient(loss, variables)
        for v, g in zip(variables, grads):
            v.assign_sub(float(lr) * g)
        return loss

    def verify():
        before = w1.numpy().copy()
        loss = step()
        if not math.isfinite(float(loss.numpy())):
            raise AssertionError("mlp-train loss not finite")
        if float(np.max(np.abs(w1.numpy() - before))) == 0.0:
            raise AssertionError("mlp-train step did not change W1")

    return step, verify, "finite loss/gradients and parameter change; spec-matched SGD step (see audit)", "Go training benchmarks are generic (T12.3); no identical Go MLP-step benchmark claimed"


WORKLOADS = {
    "elementwise-add-n65536": build_add,
    "elementwise-relu-n65536": build_relu,
    "reduction-sum-n1048576": build_sum,
    "matmul-n64": lambda: build_matmul(64),
    "matmul-n256": lambda: build_matmul(256),
    "mlp-forward-batch1": build_mlp,
    "mlp-train-step-batch1": build_mlp_train_step,
}


def calibrate(fn, target_seconds):
    reps = 1
    while True:
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        elapsed = time.perf_counter() - start
        if elapsed >= target_seconds or reps >= 1_000_000:
            return reps
        reps *= 2


def measure_workload(name, builder, mode, samples, target_seconds):
    entry = {
        "workload": name,
        "mode": mode,
        "status": "ok",
        "error": None,
        "compile_time_s": None,
        "reps_per_sample": None,
        "samples_ns_per_op": None,
        "median_ns_per_op": None,
        "cv_percent": None,
        "equivalence": None,
        "go_equivalent": None,
    }
    try:
        fn, verify, equivalence, go_equivalent = builder()
        entry["equivalence"] = equivalence
        entry["go_equivalent"] = go_equivalent
        verify()
        if mode == "graph":
            graph_fn = tf.function(fn)
            start = time.perf_counter()
            graph_fn()
            entry["compile_time_s"] = time.perf_counter() - start
            fn = graph_fn
        elif mode != "eager":
            raise ValueError(f"unknown mode {mode}")
        # Warmup (untimed), then calibrate reps per sample.
        for _ in range(3):
            fn()
        reps = calibrate(fn, target_seconds)
        entry["reps_per_sample"] = reps
        samples_ns = []
        for _ in range(samples):
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            elapsed = time.perf_counter() - start
            samples_ns.append(elapsed * 1e9 / reps)
        entry["samples_ns_per_op"] = samples_ns
        median = statistics.median(samples_ns)
        entry["median_ns_per_op"] = median
        entry["cv_percent"] = (statistics.pstdev(samples_ns) / median * 100.0) if median > 0 else None
    except Exception as exc:  # recorded, not fatal (T12.5/T37.2 policy)
        entry["status"] = "failed"
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def main():
    parser = argparse.ArgumentParser(description="TensorFlow CPU comparison harness (TASK_37 T37.2)")
    parser.add_argument("--output", default="tools/tensorflow-benchmark/results.json")
    parser.add_argument("--modes", default="eager,graph")
    parser.add_argument("--workloads", default="all")
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--target-seconds", type=float, default=0.2)
    args = parser.parse_args()

    names = list(WORKLOADS) if args.workloads == "all" else [w.strip() for w in args.workloads.split(",") if w.strip()]
    unknown = [w for w in names if w not in WORKLOADS]
    if unknown:
        parser.error(f"unknown workloads: {unknown}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    results = []
    for name in names:
        for mode in modes:
            entry = measure_workload(name, WORKLOADS[name], mode, args.samples, args.target_seconds)
            results.append(entry)
            if entry["status"] == "ok":
                print(f"{name:28s} {mode:7s} median={entry['median_ns_per_op']:>12,.0f} ns/op cv={entry['cv_percent']:.2f}%", flush=True)
            else:
                print(f"{name:28s} {mode:7s} FAILED: {entry['error']}", flush=True)

    doc = {
        "schema": "tensorflow-benchmark/1",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
            "threads": args.threads,
            "intra_op_threads_env": os.environ.get("TF_NUM_INTRAOP_THREADS"),
            "os": platform.platform(),
            "machine": platform.machine(),
        },
        "config": {"samples": args.samples, "target_seconds": args.target_seconds, "modes": modes},
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(f"wrote {args.output} ({len(results)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
