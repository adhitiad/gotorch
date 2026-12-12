"""Bangun dan tulis record konversi checkpoint framework (kontrak TASK_40 T40.3).

Modul ini adalah salinan identik di setiap direktori converter framework
(TensorFlow, JAX/Orbax, MLX); digest converter di setiap record mencakup
bytes modul ini. Record mengikuti skema ketat
`interop.FrameworkConversionRecord` schema_version 1: field ditulis dengan
nama snake_case yang sama dan tidak ada field tambahan.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import time
from pathlib import Path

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

NUMPY_DTYPE_TO_CANONICAL = {
    "bool": "bool",
    "uint8": "uint8",
    "int8": "int8",
    "int16": "int16",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "int32": "int32",
    "int64": "int64",
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
    "float64": "float64",
}

TOKEN_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
TENSOR_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
SOURCE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._/*-]+$")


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
    """Tolak budget di luar rentang yang diterima validator Go (TASK_40 T40.4)."""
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


def enforce_runtime_budget(budgets: dict, started_ns: int) -> None:
    """Tegakkan budget runtime pada batas aman konversi. Hanya angka dilaporkan."""
    elapsed = time.monotonic_ns() - started_ns
    if elapsed > budgets["max_runtime_ns"]:
        raise ConversionError(
            f"conversion runtime budget exceeded: {elapsed} ns elapsed exceeds "
            f"max_runtime_ns {budgets['max_runtime_ns']}"
        )


def estimate_disk_need(descriptions: list[dict]) -> int:
    """Estimasi konservatif kebutuhan disk puncak selama konversi."""
    payload = 0
    for description in descriptions:
        numel = 1
        for dimension in description["shape"]:
            numel *= dimension
        payload += numel * DTYPE_BYTES[description["dtype"]]
    allowance = (1 << 20) + len(descriptions) * 4096
    return payload + allowance


def require_disk_space(output: Path, needed_bytes: int) -> None:
    """Tolak sebelum menulis bila ruang bebas direktori keluaran kurang."""
    usage = shutil.disk_usage(output.parent)
    if usage.free < needed_bytes:
        raise ConversionError(
            f"insufficient disk space for conversion output: need at least "
            f"{needed_bytes} free bytes in the output directory, have {usage.free}"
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


def validate_source_name(name: str) -> None:
    if not name or len(name) > 4096 or not SOURCE_NAME_PATTERN.match(name):
        raise ConversionError(f"source name {name!r} is not a framework path")
    if name.startswith("/") or name.endswith("/") or "//" in name:
        raise ConversionError(f"source name {name!r} has an empty segment")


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


def enumerate_source_files(source_dir: Path, relative_paths: list[str]) -> list[dict]:
    """Hash berkas sumber terdaftar; nama disimpan sebagai jalur relatif POSIX."""
    entries = []
    for relative in relative_paths:
        path = source_dir / Path(relative)
        if not path.is_file():
            raise ConversionError(
                f"source file {relative!r} is missing from the source directory"
            )
        entries.append(
            {
                "name": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    entries.sort(key=lambda entry: entry["name"])
    return entries


def canonical_numpy_dtype(array) -> str:
    dtype_name = getattr(array.dtype, "name", str(array.dtype))
    canonical = NUMPY_DTYPE_TO_CANONICAL.get(dtype_name)
    if canonical is None:
        raise ConversionError(
            f"tensor uses numpy dtype {dtype_name!r} without a supported "
            "SafeTensors mapping"
        )
    return canonical


def prepare_arrays(arrays: dict, artifact: str) -> tuple[dict, list[dict]]:
    """Validasi array dan salin contiguous; kembalikan peta tulis + deskripsi."""
    import numpy as np

    write_map: dict[str, "np.ndarray"] = {}
    descriptions: list[dict] = []
    for name in sorted(arrays):
        validate_tensor_name(name)
        value = arrays[name]
        if not isinstance(value, np.ndarray):
            value = np.asarray(value)
        canonical = canonical_numpy_dtype(value)
        contiguous = np.ascontiguousarray(value)
        write_map[name] = contiguous
        descriptions.append(
            {
                "name": name,
                "shape": [int(dimension) for dimension in contiguous.shape],
                "dtype": canonical,
                "layout": "contiguous",
                "byte_order": "little",
                "storage_encoding": "raw",
                "file": artifact,
            }
        )
    return write_map, descriptions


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


def save_and_merge(
    output: Path,
    write_map: dict,
    descriptions: list[dict],
    overwrite: bool,
) -> tuple[list[dict], int, str]:
    """Tulis SafeTensors secara atomik, lalu gabungkan offset header."""
    from safetensors.numpy import save_file

    if output.exists() and not overwrite:
        raise ConversionError(
            f"output {str(output)!r} already exists; pass --overwrite to replace it"
        )
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    try:
        save_file(dict(sorted(write_map.items())), str(temporary))
        entries, size = read_safetensors_entries(temporary)
        digest = sha256_file(temporary)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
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
    return merged, size, digest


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


def build_framework_record(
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
    name_mappings: list[dict],
    aliases: list[dict],
    skipped_keys: list[dict],
) -> dict:
    """Susun record konversi framework yang siap ditulis sebagai JSON."""
    validate_budgets(budgets)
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
    source_names = [mapping["source_name"] for mapping in name_mappings]
    if source_names != sorted(source_names) or len(set(source_names)) != len(source_names):
        raise ConversionError("conversion name mappings are not sorted and unique")
    for mapping in name_mappings:
        validate_source_name(mapping["source_name"])
        if mapping["source_name"] == mapping["canonical_name"]:
            raise ConversionError(
                f"name mapping {mapping['source_name']!r} is identity and must be omitted"
            )
        if mapping["canonical_name"] not in names:
            raise ConversionError(
                f"name mapping {mapping['source_name']!r} references undeclared "
                f"tensor {mapping['canonical_name']!r}"
            )
    if len(aliases) > len(tensors):
        raise ConversionError("conversion alias groups outnumber tensors")
    skipped_names = [entry["key"] for entry in skipped_keys]
    if skipped_names != sorted(skipped_names) or len(set(skipped_names)) != len(skipped_names):
        raise ConversionError("conversion skipped keys are not sorted and unique")
    if len(skipped_keys) > budgets["max_skipped_keys"]:
        raise ConversionError(
            f"conversion skipped {len(skipped_keys)} keys, budget allows "
            f"{budgets['max_skipped_keys']}"
        )
    source_files = source["files"]
    file_names = [entry["name"] for entry in source_files]
    if file_names != sorted(file_names) or len(set(file_names)) != len(file_names):
        raise ConversionError("conversion source files are not sorted and unique")
    source_total = sum(entry["size_bytes"] for entry in source_files)
    if source_total > budgets["max_source_bytes"]:
        raise ConversionError("conversion source exceeds max_source_bytes budget")
    if output["size_bytes"] > budgets["max_output_bytes"]:
        raise ConversionError("conversion output exceeds max_output_bytes budget")
    architecture = _architecture(architecture_model_type, architecture_model_class)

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
        "producer": converter["name"],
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
    if name_mappings:
        record["name_mappings"] = name_mappings
    if aliases:
        record["aliases"] = aliases
    if skipped_keys:
        record["skipped_keys"] = skipped_keys
    return record


def write_record_json(path: str | Path, record: dict) -> None:
    data = json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    Path(path).write_bytes(data.encode("utf-8"))
