"""Konversi checkpoint PyTorch tepercaya menjadi SafeTensors + record TASK_40.

Konverter ini adalah proses eksternal yang dijalankan operator. Ia memuat
sumber dengan `weights_only=True` sebagai pertahanan berlapis, lalu menolak
segala isi yang bukan state dict tensor murni. GoTorch tidak pernah memuat
pickle; Go hanya memverifikasi keluaran SafeTensors dan record konversi.

Penggunaan:
    python convert_checkpoint.py --source model.pt --output model.safetensors \
        --record model.conversion.json --artifact-id org/model \
        --trust-level trusted_local --acknowledge-untrusted-input
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

import checkpoint_record as recordlib

SKIP_REASONS = {
    "optimizer_states": "optimizer_state",
    "optimizer": "optimizer_state",
    "lr_schedulers": "scheduler_state",
    "scheduler": "scheduler_state",
    "rng_state": "rng_state",
    "cuda_rng_state": "rng_state",
    "cuda_rng_state_all": "rng_state",
    "epoch": "training_metadata",
    "global_step": "training_metadata",
    "pytorch-lightning_version": "training_metadata",
    "loops": "training_metadata",
    "callbacks": "training_metadata",
    "checkpoint_callback_best_model_path": "training_metadata",
    "checkpoint_callback_best_model_score": "training_metadata",
    "hparams_name": "training_metadata",
    "hyper_parameters": "hyper_parameters",
    "hparams": "hyper_parameters",
}

DTYPE_TO_CANONICAL = {
    torch.bool: "bool",
    torch.uint8: "uint8",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
}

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


def detect_container(path: Path) -> str:
    with open(path, "rb") as handle:
        head = handle.read(4)
    if head.startswith(b"PK\x03\x04"):
        return "zip"
    if head.startswith(b"\x80"):
        return "pickle"
    raise ConversionError(
        "source is neither a torch zip archive nor a legacy pickle stream; "
        "a file extension is never treated as format evidence"
    )


def load_source(path: Path) -> tuple[object, str]:
    container = detect_container(path)
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - laporkan kelas, bukan payload
        raise ConversionError(
            f"source could not be loaded as a weights-only checkpoint "
            f"({type(error).__name__}); GoTorch never executes pickle"
        ) from error
    return loaded, container


def _is_tensor_map(value: dict) -> bool:
    return bool(value) and all(isinstance(item, torch.Tensor) for item in value.values())


def normalize_source(
    loaded: object, container: str
) -> tuple[dict, str, list[dict]]:
    if not isinstance(loaded, dict):
        raise ConversionError(
            f"source top-level value is {type(loaded).__name__}, not a state dict"
        )
    nested = loaded.get("state_dict")
    if isinstance(nested, dict):
        if container != "zip":
            raise ConversionError(
                "a training checkpoint in a legacy raw pickle stream is not a "
                "supported dialect"
            )
        skipped = []
        for key in sorted(loaded):
            if key == "state_dict":
                continue
            reason = SKIP_REASONS.get(key)
            if reason is None:
                raise ConversionError(
                    f"training checkpoint key {key!r} is not a recognized "
                    "optimizer/scheduler/RNG/training-metadata key; refusing to "
                    "discard it silently"
                )
            skipped.append({"key": key, "reason": reason})
        return nested, "torch_zip_training_checkpoint", skipped
    if _is_tensor_map(loaded):
        dialect = "torch_zip_state_dict" if container == "zip" else "torch_legacy_state_dict"
        return loaded, dialect, []
    offending = [
        f"{key!r} ({type(value).__name__})"
        for key, value in sorted(loaded.items())
        if not isinstance(value, torch.Tensor)
    ][:3]
    raise ConversionError(
        "source is not a verified weights-only state dict; offending leaves: "
        + ", ".join(offending)
    )


def prepare_tensors(
    state_dict: dict, artifact: str
) -> tuple[dict, list[dict], list[dict]]:
    write_map: dict[str, torch.Tensor] = {}
    descriptions: list[dict] = []
    storage_groups: dict[int, list[str]] = {}
    for name in sorted(state_dict):
        recordlib.validate_tensor_name(name)
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise ConversionError(
                f"key {name!r} holds {type(value).__name__}, not a tensor; "
                "Python objects and optimizer state are not converted"
            )
        if value.layout != torch.strided:
            raise ConversionError(
                f"tensor {name!r} uses layout {value.layout}, not strided storage"
            )
        if value.is_quantized:
            raise ConversionError(f"tensor {name!r} is quantized and is not supported")
        canonical = DTYPE_TO_CANONICAL.get(value.dtype)
        if canonical is None:
            raise ConversionError(
                f"tensor {name!r} uses dtype {value.dtype} without a supported "
                "SafeTensors mapping"
            )
        if value.numel() > 0:
            storage = value.untyped_storage().data_ptr()
            storage_groups.setdefault(storage, []).append(name)
        write_map[name] = value.detach().to("cpu").contiguous().clone()
        descriptions.append(
            {
                "name": name,
                "shape": [int(dimension) for dimension in value.shape],
                "dtype": canonical,
                "layout": "contiguous",
                "byte_order": "little",
                "storage_encoding": "raw",
                "file": artifact,
            }
        )
    aliases = []
    groups = sorted(
        (sorted(names) for names in storage_groups.values() if len(names) > 1),
        key=lambda names: names[0],
    )
    for index, names in enumerate(groups):
        aliases.append({"alias_id": f"tied{index}", "tensors": names})
    return write_map, descriptions, aliases


def write_output(
    output: Path, write_map: dict[str, torch.Tensor], overwrite: bool
) -> tuple[list[dict], int, str]:
    if output.exists() and not overwrite:
        raise ConversionError(
            f"output {str(output)!r} already exists; pass --overwrite to replace it"
        )
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    try:
        save_file(dict(sorted(write_map.items())), str(temporary))
        entries, size = recordlib.read_safetensors_entries(temporary)
        digest = recordlib.sha256_file(temporary)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return entries, size, digest


def merge_layout(descriptions: list[dict], entries: list[dict]) -> list[dict]:
    if [entry["name"] for entry in entries] != [item["name"] for item in descriptions]:
        raise ConversionError("safetensors header names do not match converted tensors")
    merged = []
    for description, entry in zip(descriptions, entries):
        if description["shape"] != entry["shape"] or description["dtype"] != entry["dtype"]:
            raise ConversionError(
                f"safetensors header for {entry['name']!r} changed shape or dtype"
            )
        merged.append(
            {
                **description,
                "byte_offset": entry["byte_offset"],
                "byte_size": entry["byte_size"],
            }
        )
    return merged


def _enforce_runtime_budget(budgets: dict, started_ns: int) -> None:
    """Tegakkan budget runtime (TASK_40 T40.4) pada batas aman konversi.

    Hanya angka yang dilaporkan; tidak ada payload di dalam pesan.
    """
    elapsed = time.monotonic_ns() - started_ns
    if elapsed > budgets["max_runtime_ns"]:
        raise ConversionError(
            f"conversion runtime budget exceeded: {elapsed} ns elapsed exceeds "
            f"max_runtime_ns {budgets['max_runtime_ns']}"
        )


def _estimate_disk_need(descriptions: list[dict]) -> int:
    """Estimasi konservatif kebutuhan disk puncak selama konversi.

    Puncak terjadi saat berkas `.partial` (yang menjadi keluaran lewat
    rename atomik) dan record ditulis. Estimasi mencakup payload tensor,
    header SafeTensors, dan record JSON dengan ruang longgar per tensor.
    """
    payload = 0
    for description in descriptions:
        numel = 1
        for dimension in description["shape"]:
            numel *= dimension
        payload += numel * recordlib.DTYPE_BYTES[description["dtype"]]
    allowance = (1 << 20) + len(descriptions) * 4096
    return payload + allowance


def _require_disk_space(output: Path, needed_bytes: int) -> None:
    """Tolak sebelum menulis bila ruang bebas direktori keluaran kurang."""
    usage = shutil.disk_usage(output.parent)
    if usage.free < needed_bytes:
        raise ConversionError(
            f"insufficient disk space for conversion output: need at least "
            f"{needed_bytes} free bytes in the output directory, have {usage.free}"
        )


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
            "conversion loads framework-serialized input and is not an OS sandbox; "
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
    source_size = config.source.stat().st_size
    if source_size > config.budgets["max_source_bytes"]:
        raise ConversionError("source exceeds max_source_bytes budget")

    lock_digest, dependencies = recordlib.read_dependency_lock(config.dependency_lock)
    recordlib.verify_installed_dependencies(dependencies)
    locked_torch = next(
        (item["version"] for item in dependencies if item["name"] == "torch"), None
    )
    if locked_torch != torch.__version__:
        raise ConversionError(
            f"torch runtime {torch.__version__} does not match dependency lock "
            f"{locked_torch}"
        )

    _enforce_runtime_budget(config.budgets, started_ns)
    loaded, container = load_source(config.source)
    state_dict, dialect, skipped = normalize_source(loaded, container)
    write_map, descriptions, aliases = prepare_tensors(
        state_dict, config.output.name
    )
    _enforce_runtime_budget(config.budgets, started_ns)
    _require_disk_space(config.output, _estimate_disk_need(descriptions))
    entries, output_size, output_digest = write_output(
        config.output, write_map, config.overwrite
    )
    if output_size > config.budgets["max_output_bytes"]:
        raise ConversionError("output exceeds max_output_bytes budget")
    _enforce_runtime_budget(config.budgets, started_ns)
    tensors = merge_layout(descriptions, entries)

    source_digest = recordlib.sha256_file(config.source)
    record_id = config.record_id or (
        f"pytorch:{config.artifact_id}:{source_digest[len('sha256:'):][:12]}"
    )
    if not IDENTIFIER_PATTERN.match(record_id):
        raise ConversionError(f"record id {record_id!r} is not an identifier")
    producer = config.producer
    producer_version = config.producer_version or torch.__version__
    if producer == "pytorch" and producer_version != torch.__version__:
        raise ConversionError(
            f"declared PyTorch producer version {producer_version} does not match "
            f"runtime {torch.__version__}"
        )
    record = recordlib.build_record(
        record_id=record_id,
        source={
            "artifact": config.source.name,
            "producer": producer,
            "producer_version": producer_version,
            "dialect": dialect,
            "size_bytes": source_size,
            "sha256": source_digest,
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
            "name": recordlib.CONVERTER_NAME,
            "version": recordlib.CONVERTER_VERSION,
            "sha256": converter_digest(),
            "license": recordlib.CONVERTER_LICENSE,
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
            "pytorch_version": torch.__version__,
            "map_location": "cpu",
            "target_byte_order": "little",
            "preserve_aliases": True,
            "strip_optimizer_state": True,
        },
        budgets=config.budgets,
        architecture_model_type=config.model_type,
        architecture_model_class=config.model_class,
        license_id=config.license_id,
        publisher=config.publisher,
        source_url=config.source_url,
        tensors=tensors,
        aliases=aliases,
        skipped_keys=skipped,
    )
    _enforce_runtime_budget(config.budgets, started_ns)
    recordlib.write_record_json(config.record, record)
    return {
        "record_id": record_id,
        "dialect": dialect,
        "tensor_count": len(tensors),
        "alias_count": len(aliases),
        "skipped_key_count": len(skipped),
        "output_bytes": output_size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--producer", default="pytorch")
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
    defaults = recordlib.default_budgets()
    for name, value in defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    return parser


def config_from_args(args: argparse.Namespace) -> ConversionConfig:
    budgets = {
        name: getattr(args, name)
        for name in recordlib.default_budgets()
    }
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
        "converted {tensor_count} tensors ({alias_count} alias groups, "
        "{skipped_key_count} skipped keys) via {dialect}; record {record_id} "
        "written to {record}".format(record=args.record, **report)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
