"""Test converter checkpoint TensorFlow (TASK_40 T40.3).

Jalankan dengan interpreter terpin:
    tools/tensorflow-checkpoint-converter/.venv/Scripts/python -m unittest \
        discover -s tools/tensorflow-checkpoint-converter -p 'test_*.py'
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

import checkpoint_record as recordlib
import convert_checkpoint as converter


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


class Tiny(tf.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = tf.Variable([[0.0, 1.0]], dtype=tf.float32, name="embed")
        self.norm = tf.Variable([1.0, 2.0], dtype=tf.float32, name="norm")


class ConverterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    def config(self, source: Path, **overrides) -> converter.ConversionConfig:
        settings = {
            "source": source,
            "output": self.directory / "model.safetensors",
            "record": self.directory / "model.conversion.json",
            "artifact_id": "tiny-tf",
            "record_id": None,
            "producer": "tensorflow",
            "producer_version": None,
            "trust_level": "trusted_local",
            "environment": "operator_local",
            "acknowledged": True,
            "model_type": "tiny-transformer",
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

    def save_checkpoint(self) -> Path:
        checkpoint = tf.train.Checkpoint(
            model=Tiny(),
            step_counter=tf.Variable(3, dtype=tf.int64, name="step_counter"),
        )
        return Path(checkpoint.save(str(self.directory / "model")))

    def assert_rejected(self, config: converter.ConversionConfig, fragment: str) -> None:
        before = config.output.exists()
        with self.assertRaises(
            (converter.ConversionError, recordlib.ConversionError)
        ) as raised:
            converter.run_conversion(config)
        self.assertIn(fragment, str(raised.exception))
        self.assertEqual(config.output.exists(), before)


class ConversionTest(ConverterTestCase):
    def test_checkpoint_variables_map_slash_to_dot_and_skip_internals(self) -> None:
        source = self.save_checkpoint()
        converter.run_conversion(self.config(source))
        record = json.loads(
            (self.directory / "model.conversion.json").read_text("utf-8")
        )
        names = [t["name"] for t in record["tensor_manifest"]["tensors"]]
        self.assertEqual(names, ["model.embed", "model.norm", "step_counter"])
        mappings = {
            m["source_name"]: m["canonical_name"] for m in record["name_mappings"]
        }
        self.assertEqual(mappings["model/embed"], "model.embed")
        reasons = {s["key"]: s["reason"] for s in record["skipped_keys"]}
        self.assertEqual(reasons["save_counter"], "training_metadata")
        self.assertEqual(reasons["_CHECKPOINTABLE_OBJECT_GRAPH"], "non_tensor_leaf")

    def test_conversion_is_byte_deterministic(self) -> None:
        source = self.save_checkpoint()
        first = self.directory / "first"
        second = self.directory / "second"
        first.mkdir()
        second.mkdir()
        converter.run_conversion(
            self.config(
                source,
                output=first / "model.safetensors",
                record=first / "model.conversion.json",
            )
        )
        converter.run_conversion(
            self.config(
                source,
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
    def test_missing_checkpoint_prefix_is_rejected(self) -> None:
        self.assert_rejected(
            self.config(self.directory / "nope"), "not a TensorFlow V2 checkpoint prefix"
        )

    def test_untrusted_level_and_missing_acknowledgement_are_rejected(self) -> None:
        source = self.save_checkpoint()
        self.assert_rejected(
            self.config(source, trust_level="untrusted"), "is not accepted"
        )
        self.assert_rejected(
            self.config(source, acknowledged=False), "not an OS sandbox"
        )

    def test_runtime_budget_is_enforced(self) -> None:
        source = self.save_checkpoint()
        budgets = recordlib.default_budgets()
        budgets["max_runtime_ns"] = 1
        self.assert_rejected(
            self.config(source, budgets=budgets), "runtime budget exceeded"
        )


if __name__ == "__main__":
    unittest.main()
