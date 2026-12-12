"""Build dan tulis record konversi checkpoint PyTorch (kontrak TASK_40).

Modul ini hanya menyusun dan menulis record JSON; ia tidak memuat sumber
PyTorch. Record mengikuti skema ketat `interop.PyTorchConversionRecord`
(schema_version 1): setiap field ditulis dengan nama snake_case yang sama
dan tidak ada field tambahan, karena parser Go menolak field asing.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

CONVERTER_NAME = "pytorch-checkpoint-converter"
CONVERTER_VERSION = "1.0.0"
CONVERTER_LICENSE = "MIT"
SCHEMA_VERSION = 1

SAFETENSORS_TOKEN_TO_DTYPE = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "U16": "uint16",
    "I32": "int32",
    "U32": "uint32",
    "I64": "int64",
    "U64": "uint64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
}

DTYPE_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
}

TOKEN_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
TENSOR_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


class ConversionError(RuntimeError):
    """Kesalahan konversi dengan pesan yang dapat ditindaklanjuti operator."""


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def default_budgets() -> dict:
    return {
        "max_source_bytes": 64 << 30,
        "max_output_bytes": 64 << 30,
        "max_tensor_count": 100000,
        "max_skipped_keys": 4096,
        "max_output_files": 1,
        "max_runtime_ns": 2 * 60 * 60 * 10**9,
    }


def validate_budgets(budgets: dict) -> None:
    """Tolak budget di luar rentang yang diterima validator Go (TASK_40 T40.4).

    Rentangnya dicerminkan dari `PyTorchConversionBudgets.Validate`: converter
    menolak lebih awal daripada menulis record yang pasti ditolak Go.
    """
    ranges = {
        "max_source_bytes": (1, (1 << 63) - 1),
        "max_output_bytes": (1, (1 << 63) - 1),
        "max_tensor_count": (1, 100000),
        "max_skipped_keys": (1, 1 << 16),
        "max_output_files": (1, 64),
        "max_runtime_ns": (1, 24 * 60 * 60 * 10**9),
    }
    for field, (low, high) in ranges.items():
        value = budgets.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ConversionError(
                f"budget {field}={value!r} is outside the supported range "
                f"[{low}, {high}]; refusing a conversion whose record Go would reject"
            )


def validate_tensor_name(name: str) -> None:
    if not name or len(name) > 4096:
        raise ConversionError(f"tensor name {name!r} is empty or too long")
    if not TENSOR_NAME_PATTERN.match(name):
        raise ConversionError(
            f"tensor name {name!r} contains characters outside [A-Za-z0-9._-]"
        )
    if name.startswith(".") or name.endswith(".") or ".." in name:
        raise ConversionError(f"tensor name {name!r} is not a canonical dotted path")


def read_dependency_lock(path: str | Path) -> tuple[str, list[dict]]:
    raw = Path(path).read_bytes()
    dependencies: dict[str, str] = {}
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.count("==") != 1:
            raise ConversionError(
                f"dependency lock line {line!r} must be a single name==version pin"
            )
        name, version = line.split("==")
        name = name.strip()
        version = version.strip()
        if not TOKEN_PATTERN.match(name):
            raise ConversionError(f"dependency lock name {name!r} is not a token")
        if not version or any(ch.isspace() for ch in version) or "*" in version:
            raise ConversionError(
                f"dependency lock version {version!r} for {name!r} is not pinned"
            )
        if name in dependencies:
            raise ConversionError(f"dependency lock repeats {name!r}")
        dependencies[name] = version
    if not dependencies:
        raise ConversionError("dependency lock is empty")
    return sha256_bytes(raw), [
        {"name": name, "version": dependencies[name]} for name in sorted(dependencies)
    ]


def verify_installed_dependencies(dependencies: list[dict]) -> None:
    drift = []
    for dependency in dependencies:
        try:
            installed = importlib.metadata.version(dependency["name"])
        except importlib.metadata.PackageNotFoundError:
            drift.append(f"{dependency['name']} is not installed")
            continue
        if installed != dependency["version"]:
            drift.append(
                f"{dependency['name']} is {installed}, lock pins {dependency['version']}"
            )
    if drift:
        raise ConversionError(
            "converter environment does not match requirements.lock: "
            + "; ".join(drift)
        )


def read_safetensors_entries(path: str | Path) -> tuple[list[dict], int]:
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ConversionError("safetensors output is shorter than its header prefix")
    header_length = int.from_bytes(data[:8], "little")
    if header_length <= 0 or 8 + header_length > len(data):
        raise ConversionError("safetensors output header length is invalid")
    try:
        header = json.loads(data[8 : 8 + header_length])
    except json.JSONDecodeError as error:
        raise ConversionError(f"safetensors output header is not JSON: {error}") from error
    if not isinstance(header, dict):
        raise ConversionError("safetensors output header is not an object")
    entries = []
    for name, raw in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(raw, dict):
            raise ConversionError(f"safetensors entry {name!r} is not an object")
        token = raw.get("dtype")
        canonical = SAFETENSORS_TOKEN_TO_DTYPE.get(token)
        if canonical is None:
            raise ConversionError(
                f"safetensors entry {name!r} uses unsupported dtype {token!r}"
            )
        shape = [int(dimension) for dimension in raw.get("shape", [])]
        offsets = raw.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ConversionError(f"safetensors entry {name!r} lacks data offsets")
        begin, end = int(offsets[0]), int(offsets[1])
        numel = 1
        for dimension in shape:
            numel *= dimension
        byte_size = end - begin
        if byte_size != numel * DTYPE_BYTES[canonical]:
            raise ConversionError(
                f"safetensors entry {name!r} declares {byte_size} bytes for {numel} "
                f"{canonical} elements"
            )
        entries.append(
            {
                "name": name,
                "shape": shape,
                "dtype": canonical,
                "byte_offset": 8 + header_length + begin,
                "byte_size": byte_size,
            }
        )
    entries.sort(key=lambda entry: entry["name"])
    return entries, len(data)


def _architecture(model_type: str | None, model_class: str | None) -> dict | None:
    if model_type is None:
        if model_class is not None:
            raise ConversionError("--model-class requires --model-type")
        return None
    if not TOKEN_PATTERN.match(model_type):
        raise ConversionError(
            f"architecture model_type {model_type!r} is not a lowercase token"
        )
    architecture = {"model_type": model_type}
    if model_class is not None:
        architecture["class"] = model_class
    return architecture


def build_record(
    *,
    record_id: str,
    source: dict,
    output: dict,
    converter: dict,
    trust: dict,
    parameters: dict,
    budgets: dict,
    architecture_model_type: str | None,
    architecture_model_class: str | None,
    license_id: str | None,
    publisher: str | None,
    source_url: str | None,
    tensors: list[dict],
    aliases: list[dict],
    skipped_keys: list[dict],
) -> dict:
    """Susun record konversi yang siap ditulis sebagai JSON deterministik."""
    if not tensors:
        raise ConversionError("conversion produced no tensors")
    if len(tensors) > budgets["max_tensor_count"]:
        raise ConversionError(
            f"conversion produced {len(tensors)} tensors, budget allows "
            f"{budgets['max_tensor_count']}"
        )
    names = [tensor["name"] for tensor in tensors]
    if names != sorted(names) or len(set(names)) != len(names):
        raise ConversionError("conversion tensors are not sorted and unique")
    if len(aliases) > len(tensors):
        raise ConversionError("conversion alias groups outnumber tensors")
    if len(skipped_keys) > budgets["max_skipped_keys"]:
        raise ConversionError(
            f"conversion skipped {len(skipped_keys)} keys, budget allows "
            f"{budgets['max_skipped_keys']}"
        )
    architecture = _architecture(architecture_model_type, architecture_model_class)
    if output["size_bytes"] > budgets["max_output_bytes"]:
        raise ConversionError("conversion output exceeds max_output_bytes budget")
    if source["size_bytes"] > budgets["max_source_bytes"]:
        raise ConversionError("conversion source exceeds max_source_bytes budget")

    file_entry = {
        "name": output["artifact"],
        "role": "weights",
        "size_bytes": output["size_bytes"],
        "sha256": output["sha256"],
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": output["artifact_id"],
        "kind": "storage",
        "format": "safetensors",
        "format_version": "1",
        "producer": CONVERTER_NAME,
        "files": [file_entry],
    }
    if architecture is not None:
        manifest["architecture"] = architecture
    if license_id:
        manifest["license"] = license_id
    if publisher or source_url:
        provenance = {}
        if publisher:
            provenance["publisher"] = publisher
        if source_url:
            provenance["source_url"] = source_url
        manifest["provenance"] = provenance

    tensor_manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": output["artifact_id"],
        "format": "safetensors",
        "format_version": "1",
        "files": [file_entry],
        "tensors": tensors,
    }
    if architecture is not None:
        tensor_manifest["architecture"] = architecture

    record = {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "source": source,
        "output": output,
        "converter": converter,
        "trust": trust,
        "parameters": parameters,
        "budgets": budgets,
        "manifest": manifest,
        "tensor_manifest": tensor_manifest,
    }
    if aliases:
        record["aliases"] = aliases
    if skipped_keys:
        record["skipped_keys"] = skipped_keys
    return record


def write_record_json(path: str | Path, record: dict) -> None:
    data = json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    Path(path).write_bytes(data.encode("utf-8"))
