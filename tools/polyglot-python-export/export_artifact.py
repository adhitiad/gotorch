#!/usr/bin/env python3
"""Reference external Python export workflow for GoTorch polyglot fixtures.

This script is NOT part of the Go module and never runs at GoTorch
inference time. It stands in for the external research/training side of
the boundary: tensors are produced here (synthetic constants standing in
for training output), converted to a bounded Safetensors artifact, and
described by a registry manifest (schema version 2) that GoTorch
validates as pure data. Pickle state never crosses the boundary: the
simulated optimizer state below is dropped by this exporter and reported
in the manifest conversion report instead of being serialized.

Pinned toolchain (recorded fixture generation):
  - CPython 3.14.5
  - PyTorch 2.12.0 (CPU wheel)
  - safetensors 0.7.0
Output is deterministic for a given toolchain: JSON is written with
sorted keys, tensor order is sorted, and no wall-clock values are used.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

VOCAB = {
    "<bos>": 0,
    "<eos>": 1,
    "<unk>": 2,
    "hello": 3,
    "world": 4,
    "gotorch": 5,
    "fixture": 6,
    "token": 7,
}
SPECIAL_TOKENS = {"<bos>": 0, "<eos>": 1, "<unk>": 2}

# Manifest minimum refers to the GoTorch module/runtime release version.
# Bump this only when the fixture starts requiring a newer runtime contract.
MIN_RUNTIME_VERSION = "0.2.6"


def simulated_training_output():
    """Stand-in for a finished training run in the producer environment.

    The values are small binary-exact constants so the Go consumption
    test can assert exact numerical parity without tolerances.
    """
    tensors = {
        "model.embed_tokens.weight": torch.tensor(
            [[0.0, 0.5, 1.0], [1.5, 2.0, 2.5], [-1.0, -0.5, 0.25], [3.0, 3.5, 4.0]],
            dtype=torch.float32,
        ),
        "model.norm.weight": torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32),
    }
    state = {
        "model": tensors,
        # This must NOT be serialized into the artifact; the exporter
        # reports it as dropped in the conversion report.
        "optimizer_state": {"step": 3, "lr": 0.001},
        "epoch": 1,
    }
    return state


def sha256_file(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    # Explicit LF keeps checked-in artifact digests identical on Windows,
    # Linux and macOS (Path.write_text otherwise uses platform newlines).
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    state = simulated_training_output()
    tensors = {name: state["model"][name].contiguous() for name in sorted(state["model"])}
    dropped = ["optimizer_state"]
    save_file(tensors, str(out / "weights.safetensors"), metadata={"format": "pt"})

    tokenizer = {"special_tokens": SPECIAL_TOKENS, "vocab": VOCAB}
    write_json(out / "tokenizer.json", tokenizer)

    vocab_digest = "sha256:" + hashlib.sha256(
        json.dumps(VOCAB, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "architecture": {"name": "llama", "variant": "fixture"},
        "artifacts": [
            {
                "digest": sha256_file(out / "tokenizer.json"),
                "format": "json",
                "name": "tokenizer",
                "path": "tokenizer.json",
                "role": "tokenizer",
                "size_bytes": (out / "tokenizer.json").stat().st_size,
            },
            {
                "digest": sha256_file(out / "weights.safetensors"),
                "format": "safetensors",
                "name": "weights",
                "path": "weights.safetensors",
                "role": "weights",
                "size_bytes": (out / "weights.safetensors").stat().st_size,
            },
        ],
        "context": {"max_context_tokens": 128},
        "conversion": {
            "dropped_fields": dropped,
            "source_format": "torch-state-dict",
            "target_format": "safetensors",
            "tool": "export_artifact.py",
            "warnings": ["fixture weights are synthetic constants, not a trained model"],
        },
        "dtypes": ["float32"],
        "license": "MIT",
        "model": {"family": "llama", "name": "polyglot-fixture"},
        "operator_requirements": [
            {"name": "Gather", "opset": 13},
            {"name": "MatMul", "opset": 13},
        ],
        "provenance": {
            "builder": "tools/polyglot-python-export export_artifact.py",
            "created_at": "2026-12-09",
            "source_digest": sha256_file(out / "weights.safetensors"),
        },
        "revision": "py-fixture-1",
        "runtime_requirements": {
            "min_runtime_version": MIN_RUNTIME_VERSION,
            "required_features": ["cpu"],
            "required_ops": ["Gather", "MatMul"],
        },
        "schema_version": 2,
        "source": {"commit": "polyglot-t24.4", "publisher": "gotorch-fixture"},
        "status": "experimental",
        "tensor_schemas": [
            {
                "dtype": "F32",
                "layout": "contiguous",
                "name": "model.embed_tokens.weight",
                "shape": [4, 3],
            },
            {
                "dtype": "F32",
                "layout": "contiguous",
                "name": "model.norm.weight",
                "shape": [3],
            },
        ],
        "tokenizer": {
            "config": "tokenizer.json",
            "digest": sha256_file(out / "tokenizer.json"),
            "files": ["tokenizer.json"],
            "required": True,
            "special_tokens": SPECIAL_TOKENS,
            "type": "wordlevel-fixture",
            "vocabulary_digest": vocab_digest,
            "vocabulary_size": len(VOCAB),
        },
    }
    write_json(out / "manifest.json", manifest)
    print(f"wrote fixture to {out}")
    print("dropped fields (reported in manifest):", ",".join(dropped))


if __name__ == "__main__":
    main()
