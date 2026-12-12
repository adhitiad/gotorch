"""Bangkitkan golden fixture checkpoint JAX/Flax (Orbax) secara deterministik.

Skrip ini membangun params pytree Flax, menimpanya dengan nilai sintetis
eksak, menyimpannya sebagai checkpoint Orbax standar, lalu menjalankan
converter dua kali dan gagal bila kedua run tidak identik byte demi byte.
Bytes direktori Orbax sendiri tidak deterministik antar-save (id OCDBT
acak), sehingga record mengikat instans sumber yang dipin di fixture.

Penggunaan:
    .venv/Scripts/python make_fixtures.py --output src/interop/testdata/jax-checkpoint
"""

from __future__ import annotations

import argparse
import dataclasses
import tempfile
from pathlib import Path

import flax.linen as nn
import jax
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp

import checkpoint_record as recordlib
import convert_checkpoint as converter

SCRIPT_DIR = Path(__file__).resolve().parent


class TinyFlaxModule(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(3, name="dense")(x)
        x = nn.LayerNorm(name="norm")(x)
        return x


def fixture_tree() -> dict:
    model = TinyFlaxModule()
    params = model.init(jax.random.PRNGKey(0), np.ones((1, 4), dtype=np.float32))["params"]
    params = dict(params)
    dense = dict(params["dense"])
    dense["kernel"] = (np.arange(12, dtype=np.float32) / 10).reshape(4, 3)
    dense["bias"] = np.zeros(3, dtype=np.float32)
    params["dense"] = dense
    norm = dict(params["norm"])
    norm["scale"] = np.ones(3, dtype=np.float32)
    norm["bias"] = np.zeros(3, dtype=np.float32)
    params["norm"] = norm
    params["q_proj"] = {
        "kernel": np.array([[0.0, 0.125], [0.25, 0.375]], dtype=ml_dtypes.bfloat16)
    }
    return {"params": params, "step": np.array(7, dtype=np.int64)}


def config_for(source: Path, output: Path, record: Path) -> converter.ConversionConfig:
    return converter.ConversionConfig(
        source=source,
        output=output,
        record=record,
        artifact_id="tiny-jax-flax",
        record_id=None,
        producer="jax",
        producer_version=None,
        trust_level="trusted_local",
        environment="operator_local",
        acknowledged=True,
        model_type="tiny-transformer",
        model_class="TinyFlaxModule",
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

    source = (target / "checkpoint").resolve()
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(source, fixture_tree(), force=True)
    checkpointer.wait_until_finished()
    report = convert_twice(
        config_for(
            source,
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
