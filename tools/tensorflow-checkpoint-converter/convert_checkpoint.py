"""Konversi checkpoint TensorFlow tepercaya menjadi SafeTensors + record T40.3.

Konverter ini adalah proses eksternal yang dijalankan operator. Ia membaca
variabel checkpoint TF V2 dengan reader data-only `tf.train.load_checkpoint`
(tanpa menjalankan graph), lalu menolak segala isi yang bukan variabel
tensor murni. GoTorch tidak pernah membuka checkpoint TF; Go hanya
memverifikasi SafeTensors dan record konversi.

Penggunaan:
    python convert_checkpoint.py --source path/to/model \
        --output model.safetensors --record model.conversion.json \
        --artifact-id org/model --trust-level trusted_local \
        --acknowledge-untrusted-input
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

import checkpoint_record as recordlib

CONVERTER_NAME = "tensorflow-checkpoint-converter"
CONVERTER_VERSION = "1.0.0"
CONVERTER_LICENSE = "MIT"
DIALECT = "tensorflow_checkpoint_v2"
VARIABLE_SUFFIX = "/.ATTRIBUTES/VARIABLE_VALUE"
OPTIMIZER_SEGMENTS = {"Adam", "Adamax", "Adadelta", "Adagrad", "RMSprop", "SGD"}

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9._:/@-]+$")
SCRIPT_DIR = Path(__file__).resolve().parent


class ConversionError(RuntimeError):
    """Kesalahan konversi yang dapat ditindaklanjuti operator."""


@dataclasses.dataclass(frozen=True)
class ConversionConfig:
    source: Path
    output: Path
    record: Path
    artifact_id: str
    record_id: str | None
    producer: str
    producer_version: str | None
    trust_level: str
    environment: str
    acknowledged: bool
    model_type: str | None
    model_class: str | None
    license_id: str | None
    publisher: str | None
    source_url: str | None
    dependency_lock: Path
    budgets: dict
    overwrite: bool


def converter_digest() -> str:
    digest = hashlib.sha256()
    for name in ("checkpoint_record.py", "convert_checkpoint.py"):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((SCRIPT_DIR / name).read_bytes())
    return "sha256:" + digest.hexdigest()


def resolve_prefix(source: Path) -> tuple[str, Path, list[str]]:
    """Temukan prefix checkpoint TF V2 dan berkas-berkasnya di direktori sumber."""
    parent = source.parent if str(source.parent) else Path(".")
    if not parent.is_dir():
        raise ConversionError(f"source directory {str(parent)!r} does not exist")
    candidates = [source]
    stepped = sorted(parent.glob(source.name + "-*.index"))
    candidates.extend(Path(str(p)[: -len(".index")]) for p in stepped)
    for candidate in candidates:
        index = Path(str(candidate) + ".index")
        if index.is_file():
            files = [
                entry.name
                for entry in sorted(parent.iterdir())
                if entry.is_file()
                and (
                    entry.name == candidate.name + ".index"
                    or entry.name.startswith(candidate.name + ".data-")
                    or entry.name == "checkpoint"
                )
            ]
            return str(candidate), parent, files
    raise ConversionError(
        "source is not a TensorFlow V2 checkpoint prefix (no .index bundle found); "
        "a file extension is never treated as format evidence"
    )


def load_variables(prefix: str) -> tuple[dict, list[dict], list[dict]]:
    """Baca variabel tensor dari checkpoint; kembalikan array, mapping, skipped."""
    try:
        reader = tf.train.load_checkpoint(prefix)
        shapes = reader.get_variable_to_shape_map()
    except Exception as error:  # noqa: BLE001 - laporkan kelas, bukan payload
        raise ConversionError(
            f"source could not be read as a TensorFlow V2 checkpoint "
            f"({type(error).__name__}); GoTorch never executes TensorFlow graphs"
        ) from error
    arrays: dict[str, object] = {}
    mappings: list[dict] = []
    skipped: list[dict] = []
    for key in sorted(shapes):
        if key == "_CHECKPOINTABLE_OBJECT_GRAPH":
            skipped.append({"key": key, "reason": "non_tensor_leaf"})
            continue
        if not key.endswith(VARIABLE_SUFFIX):
            raise ConversionError(
                f"checkpoint key {key!r} is not a recognized tensor variable; "
                "refusing to guess its meaning"
            )
        var_path = key[: -len(VARIABLE_SUFFIX)]
        if var_path == "save_counter":
            skipped.append({"key": var_path, "reason": "training_metadata"})
            continue
        if any(segment in OPTIMIZER_SEGMENTS for segment in var_path.split("/")):
            skipped.append({"key": var_path, "reason": "optimizer_state"})
            continue
        try:
            value = reader.get_tensor(key)
        except Exception as error:  # noqa: BLE001
            raise ConversionError(
                f"variable {var_path!r} could not be read ({type(error).__name__})"
            ) from error
        recordlib.validate_source_name(var_path)
        canonical = var_path.replace("/", ".")
        if canonical in arrays:
            raise ConversionError(
                f"source variables collide after name mapping at {canonical!r}"
            )
        arrays[canonical] = value
        if canonical != var_path:
            mappings.append({"source_name": var_path, "canonical_name": canonical})
    mappings.sort(key=lambda entry: entry["source_name"])
    skipped.sort(key=lambda entry: entry["key"])
    return arrays, mappings, skipped


def run_conversion(config: ConversionConfig) -> dict:
    started_ns = time.monotonic_ns()
    recordlib.validate_budgets(config.budgets)
    if config.trust_level not in ("trusted_local", "trusted_isolated"):
        raise ConversionError(
            f"trust level {config.trust_level!r} is not accepted; untrusted sources "
            "have no conversion path"
        )
    if not config.acknowledged:
        raise ConversionError(
            "conversion parses framework-serialized input and is not an OS sandbox; "
            "pass --acknowledge-untrusted-input only after verifying the source"
        )
    if not IDENTIFIER_PATTERN.match(config.artifact_id):
        raise ConversionError(f"artifact id {config.artifact_id!r} is not an identifier")
    if config.output.resolve() == config.source.resolve():
        raise ConversionError("output must not overwrite the source checkpoint")
    if config.record.resolve() == config.source.resolve():
        raise ConversionError("record must not overwrite the source checkpoint")
    if config.record.resolve() == config.output.resolve():
        raise ConversionError("record must differ from the output artifact")

    lock_digest, dependencies = recordlib.read_dependency_lock(config.dependency_lock)
    recordlib.verify_installed_dependencies(dependencies)
    locked_tf = next(
        (item["version"] for item in dependencies if item["name"] == "tensorflow"), None
    )
    if locked_tf != tf.__version__:
        raise ConversionError(
            f"tensorflow runtime {tf.__version__} does not match dependency lock "
            f"{locked_tf}"
        )

    prefix, source_dir, relative_files = resolve_prefix(config.source)
    source_files = recordlib.enumerate_source_files(source_dir, relative_files)
    recordlib.enforce_runtime_budget(config.budgets, started_ns)
    arrays, mappings, skipped = load_variables(prefix)
    index_digest = next(
        entry["sha256"] for entry in source_files if entry["name"].endswith(".index")
    )
    record_id = config.record_id or (
        f"tensorflow:{config.artifact_id}:{index_digest[len('sha256:'):][:12]}"
    )
    if not IDENTIFIER_PATTERN.match(record_id):
        raise ConversionError(f"record id {record_id!r} is not an identifier")
    producer = config.producer
    producer_version = config.producer_version or tf.__version__
    if producer == "tensorflow" and producer_version != tf.__version__:
        raise ConversionError(
            f"declared TensorFlow producer version {producer_version} does not match "
            f"runtime {tf.__version__}"
        )
    write_map, descriptions = recordlib.prepare_arrays(arrays, config.output.name)
    recordlib.enforce_runtime_budget(config.budgets, started_ns)
    recordlib.require_disk_space(config.output, recordlib.estimate_disk_need(descriptions))
    tensors, output_size, output_digest = recordlib.save_and_merge(
        config.output, write_map, descriptions, config.overwrite
    )
    if output_size > config.budgets["max_output_bytes"]:
        raise ConversionError("output exceeds max_output_bytes budget")
    recordlib.enforce_runtime_budget(config.budgets, started_ns)

    record = recordlib.build_framework_record(
        record_id=record_id,
        source={
            "producer": producer,
            "producer_version": producer_version,
            "dialect": DIALECT,
            "files": source_files,
        },
        output={
            "artifact": config.output.name,
            "artifact_id": config.artifact_id,
            "format": "safetensors",
            "format_version": "1",
            "size_bytes": output_size,
            "sha256": output_digest,
            "deterministic": True,
        },
        converter={
            "name": CONVERTER_NAME,
            "version": CONVERTER_VERSION,
            "sha256": converter_digest(),
            "license": CONVERTER_LICENSE,
            "runtime": "python_external",
            "dependency_lock_sha256": lock_digest,
            "dependencies": dependencies,
        },
        trust={
            "level": config.trust_level,
            "operator_acknowledged": True,
            "environment": config.environment,
        },
        parameters={
            "pathway": "audited_external_converter",
            "framework": "tensorflow",
            "framework_version": tf.__version__,
            "framework_runtime": True,
            "map_location": "cpu",
            "target_byte_order": "little",
            "preserve_aliases": True,
            "layout_conversion": "contiguous_copy_v1",
        },
        budgets=config.budgets,
        architecture_model_type=config.model_type,
        architecture_model_class=config.model_class,
        license_id=config.license_id,
        publisher=config.publisher,
        source_url=config.source_url,
        tensors=tensors,
        name_mappings=mappings,
        aliases=[],
        skipped_keys=skipped,
    )
    recordlib.enforce_runtime_budget(config.budgets, started_ns)
    recordlib.write_record_json(config.record, record)
    return {
        "record_id": record_id,
        "dialect": DIALECT,
        "tensor_count": len(tensors),
        "mapping_count": len(mappings),
        "skipped_key_count": len(skipped),
        "output_bytes": output_size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="checkpoint prefix")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--producer", default="tensorflow")
    parser.add_argument("--producer-version", default=None)
    parser.add_argument(
        "--trust-level", choices=("trusted_local", "trusted_isolated"), required=True
    )
    parser.add_argument(
        "--environment",
        choices=("operator_local", "dedicated_environment"),
        default="operator_local",
    )
    parser.add_argument("--acknowledge-untrusted-input", action="store_true")
    parser.add_argument("--model-type", default=None)
    parser.add_argument("--model-class", default=None)
    parser.add_argument("--license", dest="license_id", default=None)
    parser.add_argument("--publisher", default=None)
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--dependency-lock", type=Path, default=SCRIPT_DIR / "requirements.lock")
    parser.add_argument("--overwrite", action="store_true")
    for name, value in recordlib.default_budgets().items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    return parser


def config_from_args(args: argparse.Namespace) -> ConversionConfig:
    budgets = {name: getattr(args, name) for name in recordlib.default_budgets()}
    return ConversionConfig(
        source=args.source,
        output=args.output,
        record=args.record,
        artifact_id=args.artifact_id,
        record_id=args.record_id,
        producer=args.producer,
        producer_version=args.producer_version,
        trust_level=args.trust_level,
        environment=args.environment,
        acknowledged=args.acknowledge_untrusted_input,
        model_type=args.model_type,
        model_class=args.model_class,
        license_id=args.license_id,
        publisher=args.publisher,
        source_url=args.source_url,
        dependency_lock=args.dependency_lock,
        budgets=budgets,
        overwrite=args.overwrite,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_conversion(config_from_args(args))
    except (ConversionError, recordlib.ConversionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        "converted {tensor_count} tensors ({mapping_count} name mappings, "
        "{skipped_key_count} skipped keys) via {dialect}; record {record_id} "
        "written to {record}".format(record=args.record, **report)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
