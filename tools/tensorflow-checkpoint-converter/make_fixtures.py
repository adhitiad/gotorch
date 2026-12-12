"""Bangkitkan golden fixture checkpoint TensorFlow secara deterministik.

Skrip ini menulis checkpoint TF V2 kecil dari variabel sintetis, lalu
menjalankan converter yang sama dengan yang dipakai operator dua kali dan
gagal bila kedua run tidak identik byte demi byte.

Penggunaan:
    .venv/Scripts/python make_fixtures.py --output src/interop/testdata/tensorflow-checkpoint
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

import checkpoint_record as recordlib
import convert_checkpoint as converter

SCRIPT_DIR = Path(__file__).resolve().parent


class TinyBlock(tf.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = tf.Variable(
            [[0.0, 0.125], [0.25, 0.375]], dtype=tf.bfloat16, name="q_proj"
        )


class TinyModel(tf.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = tf.Variable(
            [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]], dtype=tf.float32, name="embed_tokens"
        )
        self.lm_head = tf.Variable(
            [[1.0, 1.1, 1.2], [1.3, 1.4, 1.5]], dtype=tf.float32, name="lm_head"
        )
        self.norm = tf.Variable([1.0, 1.5, 2.0], dtype=tf.float32, name="norm")
        self.layers = [TinyBlock()]


def config_for(source: Path, output: Path, record: Path) -> converter.ConversionConfig:
    return converter.ConversionConfig(
        source=source,
        output=output,
        record=record,
        artifact_id="tiny-tensorflow",
        record_id=None,
        producer="tensorflow",
        producer_version=None,
        trust_level="trusted_local",
        environment="operator_local",
        acknowledged=True,
        model_type="tiny-transformer",
        model_class="TinyTFModule",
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

    model = TinyModel()
    counter = tf.Variable(7, dtype=tf.int64, name="step_counter")
    checkpoint = tf.train.Checkpoint(model=model, step_counter=counter)
    saved = checkpoint.save(str(target / "model"))
    report = convert_twice(
        config_for(
            Path(saved),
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
