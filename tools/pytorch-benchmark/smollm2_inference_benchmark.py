#!/usr/bin/env python3
"""Isolated PyTorch SmolLM2-135M inference workload for GoTorch TASK_37 (T37.2).

Loads the pinned HuggingFaceTB/SmolLM2-135M-Instruct snapshot with
transformers AutoModelForCausalLM in float32 (the checkpoint is BF16 on
disk, so loading includes the BF16->F32 conversion — timed as part of
load and reported separately from forward timings), then runs greedy
full-forward generation on the pinned prompt token IDs
[504, 3575, 282, 4649, 314] ("The capital of France is"; tokenizer parity
for these IDs is proven on the Go side in TASK_32 T32.5 and re-checked
here when the `tokenizers` library is available).

Correctness gate before timing (identical bar to the Go test): first
next-token argmax must be 7042 ("Paris") with top logit within 0.05 of
15.965490341186523, and 4 generated tokens must be [7042, 30, 7042, 314].

An earlier manual-Llama version of this harness failed that gate
(generated [260, ...]) during T37.2 development and was replaced by this
transformers path; the failure is recorded in the T37.2 audit. The manual
implementation is not retained because its bug was never isolated —
quoting its numbers would be invalid either way.

NOT part of the GoTorch Go module (same isolation rule as the other
harnesses in this directory). Checkpoint dir via env
GOTORCH_SMOLLM2_CHECKPOINT_DIR (pinned snapshot, never vendored).
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

import threading

import torch
from transformers import AutoModelForCausalLM
import transformers

try:
    import psutil
except ImportError:  # pragma: no cover - RSS fields become null
    psutil = None


class RssSampler:
    """Samples this process RSS (psutil) until stopped; keeps the peak."""

    def __init__(self):
        self.peak = 0
        self.baseline = psutil.Process().memory_info().rss if psutil else None
        self._stop = threading.Event()
        self._thread = None

    def _loop(self):
        proc = psutil.Process()
        while not self._stop.wait(0.01):
            self.peak = max(self.peak, proc.memory_info().rss)

    def __enter__(self):
        if psutil:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return False

PROMPT = "The capital of France is"
PINNED_PROMPT_IDS = [504, 3575, 282, 4649, 314]
WANT_FIRST_TOKEN = 7042
WANT_TOP_LOGIT = 15.965490341186523
WANT_GENERATED = [7042, 30, 7042, 314]


def load_model(checkpoint_dir):
    try:
        return AutoModelForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.float32)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(checkpoint_dir, torch_dtype=torch.float32)


def greedy_run(model):
    seq = list(PINNED_PROMPT_IDS)
    generated = []
    step_ms = []
    top_logit = None
    with torch.no_grad():
        for _ in range(4):
            t0 = time.perf_counter()
            logits = model(input_ids=torch.tensor([seq])).logits[0, -1]
            step_ms.append((time.perf_counter() - t0) * 1e3)
            top = int(torch.argmax(logits).item())
            if top_logit is None:
                top_logit = float(logits[top].item())
            generated.append(top)
            seq.append(top)
    return generated, step_ms, top_logit


def main():
    parser = argparse.ArgumentParser(description="PyTorch SmolLM2 inference harness (TASK_37 T37.2)")
    parser.add_argument("--output", default="tools/pytorch-benchmark/results-smollm2-t37.json")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--load-runs", type=int, default=3)
    args = parser.parse_args()

    checkpoint_dir = os.environ.get("GOTORCH_SMOLLM2_CHECKPOINT_DIR", "")
    if not checkpoint_dir:
        parser.error("GOTORCH_SMOLLM2_CHECKPOINT_DIR is not set (pinned snapshot required)")

    torch.set_num_threads(args.threads)

    tokenizer_note = "pinned ids used; tokenizers library unavailable"
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(os.path.join(checkpoint_dir, "tokenizer.json"))
        ids = tok.encode(PROMPT).ids
        if ids != PINNED_PROMPT_IDS:
            raise SystemExit(f"CORRECTNESS FAIL: tokenizer ids {ids} != pinned {PINNED_PROMPT_IDS}")
        tokenizer_note = "tokenizers library encode matches pinned ids"
    except ImportError:
        pass

    load_ms_runs = []
    model = None
    rss = RssSampler()
    with rss:
        for _ in range(args.load_runs):
            t0 = time.perf_counter()
            model = load_model(checkpoint_dir)
            model.eval()
            load_ms_runs.append((time.perf_counter() - t0) * 1e3)

    generated, _, top_logit = greedy_run(model)  # correctness + warmup (untimed)
    if generated != WANT_GENERATED:
        raise SystemExit(f"CORRECTNESS FAIL: generated {generated}, want {WANT_GENERATED}")
    if abs(top_logit - WANT_TOP_LOGIT) > 0.05:
        raise SystemExit(f"CORRECTNESS FAIL: first top logit {top_logit}, want {WANT_TOP_LOGIT}±0.05")

    ttft_ms_runs, step_ms_runs = [], []
    for _ in range(args.runs):
        gen, step_ms, _ = greedy_run(model)
        if gen != WANT_GENERATED:
            raise SystemExit(f"CORRECTNESS FAIL on timed run: {gen}")
        ttft_ms_runs.append(step_ms[0])
        step_ms_runs.extend(step_ms[1:])

    entry = {
        "workload": "smollm2-inference-135m",
        "mode": "eager-transformers",
        "status": "ok",
        "error": None,
        "equivalence": "same pinned BF16 checkpoint converted to float32, same prompt ids, greedy full-forward generation; argmax/logit gated vs Go reference",
        "go_equivalent": "LoadExecutableHuggingFaceCheckpoint + forwardDecoderOnly greedy (TASK_32 T32.5)",
        "load_ms_runs": load_ms_runs,
        "load_ms_median": statistics.median(load_ms_runs),
        "ttft_ms_runs": ttft_ms_runs,
        "ttft_ms_median": statistics.median(ttft_ms_runs),
        "generate_step_ms_runs": step_ms_runs,
        "generate_step_ms_median": statistics.median(step_ms_runs),
        "generated_ids": generated,
        "top_token": WANT_FIRST_TOKEN,
        "top_logit": top_logit,
        "tokenizer_note": tokenizer_note,
        "rss_baseline_bytes": rss.baseline,
        "rss_peak_during_load_bytes": rss.peak if psutil else None,
        "rss_peak_delta_load_bytes": (rss.peak - rss.baseline) if psutil and rss.baseline is not None else None,
    }
    doc = {
        "schema": "pytorch-benchmark/1",
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": torch.get_num_threads(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "checkpoint_dir_env": "GOTORCH_SMOLLM2_CHECKPOINT_DIR",
        },
        "config": {"runs": args.runs, "load_runs": args.load_runs, "prompt": PROMPT, "prompt_ids": PINNED_PROMPT_IDS},
        "results": [entry],
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(f"generated={entry['generated_ids']} top_logit={top_logit:.6f}")
    print(f"load_ms_median={entry['load_ms_median']:.1f} ttft_ms_median={entry['ttft_ms_median']:.1f} gen_step_ms_median={entry['generate_step_ms_median']:.1f}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
