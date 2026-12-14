#!/usr/bin/env python3
"""Isolated PyTorch SmolLM2-135M incremental-KV workload for GoTorch TASK_44 (T44.3).

Companion to smollm2_inference_benchmark.py (full-forward). Loads the same
pinned HuggingFaceTB/SmolLM2-135M-Instruct snapshot in float32, then runs
greedy generation with the transformers KV cache: one prefill call over
the pinned prompt token IDs [504, 3575, 282, 4649, 314], then one
single-token decode call per generated token with past_key_values.

Correctness gate before timing (identical bar to the Go incremental
harness): first next-token argmax must be 7042 ("Paris") with top logit
within 0.05 of 15.965490341186523, and 4 generated tokens must be
[7042, 30, 7042, 314]. Incremental logits are additionally compared
against full-forward logits at every step in the Go harness; here the
token/logit gate above is the retained bar.

NOT part of the GoTorch Go module. Checkpoint dir via env
GOTORCH_SMOLLM2_CHECKPOINT_DIR (pinned snapshot, never vendored).
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time
from datetime import datetime, timezone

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


def greedy_run_incremental(model):
    generated = []
    prefill_ms = None
    decode_ms = []
    top_logit = None
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(input_ids=torch.tensor([PINNED_PROMPT_IDS]), use_cache=True)
        prefill_ms = (time.perf_counter() - t0) * 1e3
        past = out.past_key_values
        logits = out.logits[0, -1]
        for step in range(4):
            top = int(torch.argmax(logits).item())
            if top_logit is None:
                top_logit = float(logits[top].item())
            generated.append(top)
            if step == 3:
                break
            t0 = time.perf_counter()
            out = model(
                input_ids=torch.tensor([[top]]),
                past_key_values=past,
                use_cache=True,
            )
            decode_ms.append((time.perf_counter() - t0) * 1e3)
            past = out.past_key_values
            logits = out.logits[0, -1]
    return generated, prefill_ms, decode_ms, top_logit


def main():
    parser = argparse.ArgumentParser(description="PyTorch SmolLM2 incremental-KV harness (TASK_44 T44.3)")
    parser.add_argument("--output", default="tools/pytorch-benchmark/results-smollm2-incremental-t44.json")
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

    generated, _, _, top_logit = greedy_run_incremental(model)  # correctness + warmup (untimed)
    if generated != WANT_GENERATED:
        raise SystemExit(f"CORRECTNESS FAIL: generated {generated}, want {WANT_GENERATED}")
    if abs(top_logit - WANT_TOP_LOGIT) > 0.05:
        raise SystemExit(f"CORRECTNESS FAIL: first top logit {top_logit}, want {WANT_TOP_LOGIT}±0.05")

    prefill_ms_runs, decode_ms_runs = [], []
    for _ in range(args.runs):
        gen, prefill_ms, decode_ms, _ = greedy_run_incremental(model)
        if gen != WANT_GENERATED:
            raise SystemExit(f"CORRECTNESS FAIL on timed run: {gen}")
        prefill_ms_runs.append(prefill_ms)
        decode_ms_runs.extend(decode_ms)

    entry = {
        "workload": "smollm2-inference-135m",
        "mode": "eager-incremental-transformers",
        "status": "ok",
        "error": None,
        "equivalence": "same pinned BF16 checkpoint converted to float32, same prompt ids, greedy incremental generation with past_key_values; argmax/logit gated (Go side additionally bit-compares logits vs full-forward)",
        "go_equivalent": "LoadExecutableHuggingFaceCheckpoint + ForwardWithKV greedy (TASK_44 T44.3)",
        "load_ms_runs": load_ms_runs,
        "load_ms_median": statistics.median(load_ms_runs),
        "prefill_ms_runs": prefill_ms_runs,
        "prefill_ms_median": statistics.median(prefill_ms_runs),
        "decode_step_ms_runs": decode_ms_runs,
        "decode_step_ms_median": statistics.median(decode_ms_runs),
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
            "checkpoint_dir_env": "GOTORCH_SMOLLM2_CHECKPOINT_DIR",
        },
        "config": {"runs": args.runs, "load_runs": args.load_runs, "prompt": PROMPT, "prompt_ids": PINNED_PROMPT_IDS},
        "results": [entry],
    }
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(f"generated={entry['generated_ids']} top_logit={top_logit:.6f}")
    print(f"load_ms_median={entry['load_ms_median']:.1f} prefill_ms_median={entry['prefill_ms_median']:.1f} decode_step_ms_median={entry['decode_step_ms_median']:.1f}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
