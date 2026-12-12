"""Test converter paket MLX (TASK_40 T40.3).

Jalankan dengan interpreter terpin:
    tools/mlx-checkpoint-converter/.venv/Scripts/python -m unittest \
        discover -s tools/mlx-checkpoint-converter -p 'test_*.py'
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import checkpoint_record as recordlib
import convert_checkpoint as converter


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


class ConverterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    def config(self, source: Path, **overrides) -> converter.ConversionConfig:
        settings = {
            "source": source,
            "config": None,
            "output": self.directory / "model.safetensors",
            "record": self.directory / "model.conversion.json",
            "artifact_id": "tiny-mlx",
            "record_id": None,
            "producer": "mlx",
            "producer_version": "0.32.5",
            "trust_level": "trusted_local",
            "environment": "operator_local",
            "acknowledged": True,
            "model_type": None,
            "model_class": None,
            "license_id": None,
            "publisher": None,
            "source_url": None,
            "dependency_lock": Path(converter.__file__).resolve().parent
            / "requirements.lock",
            "budgets": recordlib.default_budgets(),
            "overwrite": True,
        }
        settings.update(overrides)
        return converter.ConversionConfig(**settings)

    def save_package(
        self,
        arrays: dict | None = None,
        config: dict | None = None,
        name: str = "weights.safetensors",
    ) -> tuple[Path, Path | None]:
        weights = self.directory / name
        save_file(
            arrays
            if arrays is not None
            else {"model.weight": np.ones((2, 2), dtype=np.float32)},
            str(weights),
        )
        config_path = None
        if config is not None:
            config_path = self.directory / "config.json"
            config_path.write_bytes(
                (json.dumps(config, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
        return weights, config_path

    def assert_rejected(self, config: converter.ConversionConfig, fragment: str) -> None:
        before = config.output.exists()
        with self.assertRaises(
            (converter.ConversionError, recordlib.ConversionError)
        ) as raised:
            converter.run_conversion(config)
        self.assertIn(fragment, str(raised.exception))
        self.assertEqual(config.output.exists(), before)


class ConversionTest(ConverterTestCase):
    def test_package_with_config_supplies_identity(self) -> None:
        weights, config_path = self.save_package(
            config={"model_type": "tiny-mlx", "mlx_version": "0.32.5"}
        )
        converter.run_conversion(
            self.config(weights, config=config_path, producer_version=None)
        )
        record = json.loads(
            (self.directory / "model.conversion.json").read_text("utf-8")
        )
        self.assertEqual(record["parameters"]["framework_runtime"], False)
        self.assertEqual(record["parameters"]["framework_version"], "0.32.5")
        self.assertEqual(
            record["manifest"]["architecture"]["model_type"], "tiny-mlx"
        )
        self.assertEqual(
            [f["name"] for f in record["source"]["files"]],
            ["config.json", "weights.safetensors"],
        )

    def test_conversion_is_byte_deterministic(self) -> None:
        weights, _ = self.save_package()
        first = self.directory / "first"
        second = self.directory / "second"
        first.mkdir()
        second.mkdir()
        converter.run_conversion(
            self.config(
                weights,
                output=first / "model.safetensors",
                record=first / "model.conversion.json",
            )
        )
        converter.run_conversion(
            self.config(
                weights,
                output=second / "model.safetensors",
                record=second / "model.conversion.json",
            )
        )
        self.assertEqual(
            sha256_file(first / "model.safetensors"),
            sha256_file(second / "model.safetensors"),
        )
        self.assertEqual(
            sha256_file(first / "model.conversion.json"),
            sha256_file(second / "model.conversion.json"),
        )


class RejectionTest(ConverterTestCase):
    def test_missing_producer_version_is_rejected(self) -> None:
        weights, _ = self.save_package()
        self.assert_rejected(
            self.config(weights, producer_version=None),
            "MLX producer version is required",
        )

    def test_config_in_another_directory_is_rejected(self) -> None:
        weights, _ = self.save_package()
        elsewhere = self.directory / "elsewhere"
        elsewhere.mkdir()
        config_path = elsewhere / "config.json"
        config_path.write_text('{"model_type": "tiny-mlx"}', "utf-8")
        self.assert_rejected(
            self.config(weights, config=config_path),
            "must sit beside the weights file",
        )

    def test_garbage_source_is_rejected(self) -> None:
        junk = self.directory / "weights.safetensors"
        junk.write_bytes(b"not a safetensors package")
        self.assert_rejected(self.config(junk), "MLX SafeTensors package")

    def test_invalid_tensor_name_is_rejected(self) -> None:
        weights, _ = self.save_package(
            arrays={"bad/name": np.ones(2, dtype=np.float32)}
        )
        self.assert_rejected(self.config(weights), "bad/name")


if __name__ == "__main__":
    unittest.main()
