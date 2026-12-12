"""Bangkitkan golden fixture TASK_40 secara deterministik.

Skrip ini menulis sumber checkpoint PyTorch kecil, menormalkan metadata
serialisasi yang tidak deterministik, lalu menjalankan konverter yang sama
dengan yang dipakai operator. Keluaran SafeTensors dan record konversi harus
identik byte demi byte pada regenerasi; skrip memverifikasinya dengan
menjalankan konversi kedua di direktori sementara.

Penggunaan:
    .venv/Scripts/python make_fixtures.py --output src/interop/testdata/pytorch-checkpoint
"""

from __future__ import annotations

import argparse
import dataclasses
import tempfile
import zipfile
from pathlib import Path

import torch

import checkpoint_record as recordlib
import convert_checkpoint as converter

SCRIPT_DIR = Path(__file__).resolve().parent


def normalize_torch_archive(path: Path) -> None:
    """Tulis ulang arsip torch dengan serialization_id nol agar deterministik."""
    if converter.detect_container(path) != "zip":
        return
    with zipfile.ZipFile(path) as source:
        members = [(info, source.read(info.filename)) for info in source.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as target:
        for info, data in members:
            if info.filename.endswith(".data/serialization_id"):
                data = b"\x00" * len(data)
            entry = zipfile.ZipInfo(info.filename, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED
            target.writestr(entry, data)


def state_dict_fixture() -> dict:
    embeddings = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10.0
    return {
        "model.embed_tokens.weight": embeddings,
        "model.lm_head.weight": embeddings,
        "model.norm.weight": torch.tensor([1.0, 1.5, 2.0], dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": (
            torch.arange(9, dtype=torch.bfloat16).reshape(3, 3) / 8.0
        ),
        "model.rotary.inv_freq": torch.tensor([1.0, 0.5], dtype=torch.float32),
    }


def training_fixture() -> dict:
    return {
        "state_dict": {
            "model.embed_tokens.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "model.norm.weight": torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32),
            "model.layers.0.mlp.up_proj.weight": torch.arange(
                9, dtype=torch.float32
            ).reshape(3, 3),
        },
        "optimizer_states": [{"param_groups": [{"lr": 0.001}], "state": {"step": 7}}],
        "lr_schedulers": [{"base_lrs": [0.001], "last_epoch": 7}],
        "epoch": 3,
        "global_step": 120,
        "pytorch-lightning_version": "2.4.0",
        "hyper_parameters": {"hidden_size": 8, "num_layers": 1},
        "rng_state": torch.tensor([11, 22, 33], dtype=torch.uint8),
    }


def config_for(
    source: Path, output: Path, record: Path, artifact_id: str, model_type: str
) -> converter.ConversionConfig:
    return converter.ConversionConfig(
        source=source,
        output=output,
        record=record,
        artifact_id=artifact_id,
        record_id=None,
        producer="pytorch",
        producer_version=None,
        trust_level="trusted_local",
        environment="operator_local",
        acknowledged=True,
        model_type=model_type,
        model_class="TinyTransformerForCausalLM",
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
                raise SystemExit(
                    f"{name} is not byte-identical between two conversion runs"
                )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, required=True, help="fixture directory"
    )
    args = parser.parse_args(argv)
    target = args.output
    target.mkdir(parents=True, exist_ok=True)

    state_source = target / "state_dict.pt"
    torch.save(state_dict_fixture(), state_source)
    normalize_torch_archive(state_source)
    state_report = convert_twice(
        config_for(
            state_source,
            target / "state_dict.safetensors",
            target / "state_dict.conversion.json",
            "tiny-state-dict",
            "tiny-transformer",
        )
    )

    training_source = target / "lightning.ckpt"
    torch.save(training_fixture(), training_source)
    normalize_torch_archive(training_source)
    training_report = convert_twice(
        config_for(
            training_source,
            target / "lightning.safetensors",
            target / "lightning.conversion.json",
            "tiny-training-checkpoint",
            "tiny-transformer",
        )
    )

    for report in (state_report, training_report):
        print(
            "{record_id}: {tensor_count} tensors, {alias_count} alias groups, "
            "{skipped_key_count} skipped keys, dialect {dialect}".format(**report)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
