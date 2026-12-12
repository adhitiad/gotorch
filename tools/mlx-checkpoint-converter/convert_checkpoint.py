"""Konversi paket checkpoint MLX tepercaya menjadi SafeTensors + record T40.3.

Paket checkpoint MLX (misalnya keluaran mlx-lm) adalah berkas SafeTensors
plus config.json opsional — format pertukaran non-eksekusi. Konverter ini
adalah proses eksternal yang dijalankan operator; ia membaca paket sebagai
data murni dengan library safetensors terpin tanpa impor runtime MLX
(wheel MLX untuk host referensi Windows tidak dapat dimuat, lihat audit
TASK_40 T40.3). GoTorch hanya memverifikasi SafeTensors keluaran dan record.

Penggunaan:
    python convert_checkpoint.py --source path/to/weights.safetensors \
        --config path/to/config.json \
        --output model.safetensors --record model.conversion.json \
        --artifact-id org/model --trust-level trusted_local \
        --acknowledge-untrusted-input --producer-version 0.32.5
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import checkpoint_record as recordlib

CONVERTER_NAME = "mlx-checkpoint-converter"
CONVERTER_VERSION = "1.0.0"
CONVERTER_LICENSE = "MIT"
DIALECT = "mlx_safetensors_package"

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9._:/@-]+$")
SCRIPT_DIR = Path(__file__).resolve().parent


class ConversionError(RuntimeError):
    """Kesalahan konversi yang dapat ditindaklanjuti operator."""


@dataclasses.dataclass(frozen=True)
class ConversionConfig:
    source: Path
    config: Path | None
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


def read_package_config(path: Path) -> dict:
    try:
        data = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise ConversionError(
            f"MLX package config could not be read as JSON ({type(error).__name__})"
        ) from error
    if not isinstance(data, dict):
        raise ConversionError("MLX package config is not a JSON object")
    return data


def load_package_arrays(source: Path) -> dict:
    from safetensors.numpy import load_file

    try:
        arrays = load_file(str(source))
    except Exception as error:  # noqa: BLE001 - laporkan kelas, bukan payload
        raise ConversionError(
            f"source could not be read as an MLX SafeTensors package "
            f"({type(error).__name__}); only the non-executable SafeTensors "
            "package dialect is accepted"
        ) from error
    if not arrays:
        raise ConversionError("MLX package declares no tensors")
    return arrays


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
    if not config.source.is_file():
        raise ConversionError(f"source {str(config.source)!r} is not a regular file")
    if config.output.resolve() == config.source.resolve():
        raise ConversionError("output must not overwrite the source checkpoint")
    if config.record.resolve() == config.source.resolve():
        raise ConversionError("record must not overwrite the source checkpoint")
    if config.record.resolve() == config.output.resolve():
        raise ConversionError("record must differ from the output artifact")

    lock_digest, dependencies = recordlib.read_dependency_lock(config.dependency_lock)
    recordlib.verify_installed_dependencies(dependencies)

    package_config: dict = {}
    relative_files = [config.source.name]
    if config.config is not None:
        if not config.config.is_file():
            raise ConversionError(f"config {str(config.config)!r} is not a regular file")
        if config.config.resolve().parent != config.source.resolve().parent:
            raise ConversionError(
                "MLX package config must sit beside the weights file so both are "
                "covered by the same source directory digests"
            )
        package_config = read_package_config(config.config)
        if config.config.name not in relative_files:
            relative_files.append(config.config.name)
    source_files = recordlib.enumerate_source_files(
        config.source.parent, relative_files
    )
    recordlib.enforce_runtime_budget(config.budgets, started_ns)
    arrays = load_package_arrays(config.source)
    producer = config.producer
    producer_version = (
        config.producer_version
        or (str(package_config["mlx_version"]) if "mlx_version" in package_config else None)
    )
    if producer_version is None:
        raise ConversionError(
            "MLX producer version is required (--producer-version or mlx_version in "
            "the package config); without a runtime it is never guessed"
        )
    model_type = config.model_type
    if model_type is None and isinstance(package_config.get("model_type"), str):
        model_type = package_config["model_type"]
    record_id = config.record_id or (
        f"mlx:{config.artifact_id}:"
        f"{next(e['sha256'] for e in source_files if e['name'] == config.source.name)[len('sha256:'):][:12]}"
    )
    if not IDENTIFIER_PATTERN.match(record_id):
        raise ConversionError(f"record id {record_id!r} is not an identifier")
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
            "framework": "mlx",
            "framework_version": producer_version,
            "framework_runtime": False,
            "map_location": "cpu",
            "target_byte_order": "little",
            "preserve_aliases": True,
            "layout_conversion": "contiguous_copy_v1",
        },
        budgets=config.budgets,
        architecture_model_type=model_type,
        architecture_model_class=config.model_class,
        license_id=config.license_id,
        publisher=config.publisher,
        source_url=config.source_url,
        tensors=tensors,
        name_mappings=[],
        aliases=[],
        skipped_keys=[],
    )
    recordlib.enforce_runtime_budget(config.budgets, started_ns)
    recordlib.write_record_json(config.record, record)
    return {
        "record_id": record_id,
        "dialect": DIALECT,
        "tensor_count": len(tensors),
        "mapping_count": 0,
        "skipped_key_count": 0,
        "output_bytes": output_size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="MLX weights.safetensors")
    parser.add_argument("--config", type=Path, default=None, help="optional package config.json beside the weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--producer", default="mlx")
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
        config=args.config,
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
