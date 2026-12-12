"""Bangkitkan golden fixture paket MLX secara deterministik.

Runtime MLX tidak dapat dimuat di host referensi Windows (wheel hanya
berisi .pyd tanpa backend yang dapat dimuat), sehingga fixture paket
ditulis dengan library safetensors terpin memakai nama tensor konvensi
MLX dan konstanta sintetis eksak (preseden fixture polyglot). Skrip lalu
menjalankan converter dua kali dan gagal bila kedua run tidak identik.

Penggunaan:
    .venv/Scripts/python make_fixtures.py --output src/interop/testdata/mlx-checkpoint
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import checkpoint_record as recordlib
import convert_checkpoint as converter

SCRIPT_DIR = Path(__file__).resolve().parent


def package_arrays() -> dict:
    return {
        "model.embed_tokens.weight": (np.arange(12, dtype=np.float32) / 10).reshape(4, 3),
        "model.layers.0.self_attn.q_proj.weight": (
            np.arange(9, dtype=np.float16) / np.float16(8)
        ).reshape(3, 3),
        "model.norm.weight": np.array([1.0, 1.5, 2.0], dtype=np.float32),
        "model.rotary.inv_freq": np.array([1, 2], dtype=np.int64),
    }


def config_for(
    source: Path, config: Path, output: Path, record: Path
) -> converter.ConversionConfig:
    return converter.ConversionConfig(
        source=source,
        config=config,
        output=output,
        record=record,
        artifact_id="tiny-mlx",
        record_id=None,
        producer="mlx",
        producer_version=None,
        trust_level="trusted_local",
        environment="operator_local",
        acknowledged=True,
        model_type=None,
        model_class=None,
        license_id="Apache-2.0",
        publisher="gotorch-tests",
        source_url=None,
        dependency_lock=SCRIPT_DIR / "requirements.lock",
        budgets=recordlib.default_budgets(),
        overwrite=True,
    )


def convert_twice(config: converter.ConversionConfig) -> dict:
    report = converter.run_conversion(config)
    with tempfile.TemporaryDirectory() as temporary:
        copy = dataclasses.replace(
            config,
            output=Path(temporary) / config.output.name,
            record=Path(temporary) / config.record.name,
        )
        converter.run_conversion(copy)
        for name in (config.output.name, config.record.name):
            if recordlib.sha256_file(config.output.parent / name) != recordlib.sha256_file(
                Path(temporary) / name
            ):
                raise SystemExit(f"{name} is not byte-identical between two conversion runs")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="fixture directory")
    args = parser.parse_args(argv)
    target = args.output
    target.mkdir(parents=True, exist_ok=True)

    weights = target / "weights.safetensors"
    save_file(package_arrays(), str(weights))
    config_path = target / "config.json"
    config_data = {"hidden_size": 3, "mlx_version": "0.32.5", "model_type": "tiny-mlx"}
    config_path.write_bytes(
        (json.dumps(config_data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    report = convert_twice(
        config_for(
            weights,
            config_path,
            target / "model.safetensors",
            target / "model.conversion.json",
        )
    )
    print(
        "{record_id}: {tensor_count} tensors, {mapping_count} mappings, "
        "{skipped_key_count} skipped keys, dialect {dialect}".format(**report)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
