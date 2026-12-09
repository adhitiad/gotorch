#!/usr/bin/env python3
"""Verify a polyglot fixture directory without running GoTorch.

Checks, using only the pinned producer toolchain:
  - every artifact digest and size in manifest.json matches the bytes
    on disk;
  - every declared tensor schema matches the Safetensors tensor it
    names (dtype token and shape);
  - tokenizer special tokens agree with the tokenizer file.

Exits non-zero on the first mismatch. This verification is optional
tooling outside the Go build/test path; the Go consumption test under
src/registry/testdata consumes the checked-in fixture directly and
needs no Python at all.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from safetensors import safe_open


def sha256_file(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, help="fixture directory")
    args = parser.parse_args()
    root = Path(args.dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    for artifact in manifest["artifacts"]:
        path = root.joinpath(*artifact["path"].split("/"))
        if not path.is_file():
            print(f"missing artifact: {artifact['path']}", file=sys.stderr)
            return 1
        if sha256_file(path) != artifact["digest"]:
            print(f"digest mismatch: {artifact['path']}", file=sys.stderr)
            return 1
        if path.stat().st_size != artifact["size_bytes"]:
            print(f"size mismatch: {artifact['path']}", file=sys.stderr)
            return 1

    weights = next(a for a in manifest["artifacts"] if a["format"] == "safetensors")
    declared = {schema["name"]: schema for schema in manifest["tensor_schemas"]}
    with safe_open(str(root / weights["path"]), framework="pt") as handle:
        actual = {key: handle.get_slice(key) for key in handle.keys()}
    if set(actual) != set(declared):
        print(f"tensor name mismatch: disk={sorted(actual)} manifest={sorted(declared)}", file=sys.stderr)
        return 1
    for name, schema in declared.items():
        tensor_slice = actual[name]
        if list(tensor_slice.get_shape()) != schema["shape"]:
            print(f"shape mismatch for {name}", file=sys.stderr)
            return 1
        if tensor_slice.get_dtype() != schema["dtype"]:
            print(f"dtype mismatch for {name}: {tensor_slice.get_dtype()}", file=sys.stderr)
            return 1

    tokenizer_artifacts = [a for a in manifest["artifacts"] if a.get("role") == "tokenizer"]
    if len(tokenizer_artifacts) != 1:
        print("manifest must declare exactly one tokenizer artifact", file=sys.stderr)
        return 1
    tokenizer_artifact = tokenizer_artifacts[0]
    tokenizer_metadata = manifest.get("tokenizer", {})
    if tokenizer_metadata.get("config") != tokenizer_artifact["path"]:
        print("tokenizer config path does not match the tokenizer artifact", file=sys.stderr)
        return 1
    if tokenizer_metadata.get("digest") != tokenizer_artifact["digest"]:
        print("tokenizer metadata digest does not match the tokenizer artifact digest", file=sys.stderr)
        return 1

    tokenizer_path = root.joinpath(*tokenizer_artifact["path"].split("/"))
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if tokenizer["special_tokens"] != tokenizer_metadata["special_tokens"]:
        print("special token mismatch between tokenizer file and manifest", file=sys.stderr)
        return 1
    vocab = tokenizer.get("vocab")
    if not isinstance(vocab, dict):
        print("tokenizer vocab must be an object", file=sys.stderr)
        return 1
    actual_vocab_digest = "sha256:" + hashlib.sha256(
        json.dumps(vocab, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if tokenizer_metadata.get("vocabulary_digest") != actual_vocab_digest:
        print("tokenizer vocabulary digest mismatch", file=sys.stderr)
        return 1
    if tokenizer_metadata.get("vocabulary_size") != len(vocab):
        print("tokenizer vocabulary size mismatch", file=sys.stderr)
        return 1

    dropped = manifest.get("conversion", {}).get("dropped_fields", [])
    print(f"fixture OK: {len(manifest['artifacts'])} artifacts, {len(declared)} tensors")
    print("conversion dropped fields:", ",".join(dropped) or "(none)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
