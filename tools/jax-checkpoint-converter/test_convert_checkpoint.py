"""Test converter checkpoint JAX/Flax/Orbax (TASK_40 T40.3).

Jalankan dengan interpreter terpin:
    tools/jax-checkpoint-converter/.venv/Scripts/python -m unittest \
        discover -s tools/jax-checkpoint-converter -p 'test_*.py'
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp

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
            "output": self.directory / "model.safetensors",
            "record": self.directory / "model.conversion.json",
            "artifact_id": "tiny-jax",
            "record_id": None,
            "producer": "jax",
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

    def save_tree(self, tree: dict, name: str = "checkpoint") -> Path:
        path = (self.directory / name).resolve()
        checkpointer = ocp.StandardCheckpointer()
        checkpointer.save(path, tree, force=True)
        checkpointer.wait_until_finished()
        return path

    def assert_rejected(self, config: converter.ConversionConfig, fragment: str) -> None:
        before = config.output.exists()
        with self.assertRaises(
            (converter.ConversionError, recordlib.ConversionError)
        ) as raised:
            converter.run_conversion(config)
        self.assertIn(fragment, str(raised.exception))
        self.assertEqual(config.output.exists(), before)


class ConversionTest(ConverterTestCase):
    def test_params_subtree_is_exported_with_prefix_stripped(self) -> None:
        source = self.save_tree(
            {
                "params": {
                    "dense": {"kernel": np.ones((2, 2), dtype=np.float32)},
                    "norm": {"scale": np.ones(2, dtype=np.float32)},
                },
                "step": np.array(9, dtype=np.int64),
            }
        )
        converter.run_conversion(self.config(source))
        record = json.loads(
            (self.directory / "model.conversion.json").read_text("utf-8")
        )
        names = [t["name"] for t in record["tensor_manifest"]["tensors"]]
        self.assertEqual(names, ["dense.kernel", "norm.scale"])
        mappings = {
            m["source_name"]: m["canonical_name"] for m in record["name_mappings"]
        }
        self.assertEqual(mappings["params/dense/kernel"], "dense.kernel")
        self.assertEqual(
            record["skipped_keys"],
            [{"key": "step", "reason": "training_metadata"}],
        )

    def test_conversion_is_byte_deterministic_for_a_fixed_source(self) -> None:
        source = self.save_tree(
            {"params": {"dense": {"kernel": np.ones((2, 2), dtype=np.float32)}}}
        )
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
    def test_missing_params_subtree_is_rejected(self) -> None:
        source = self.save_tree({"step": np.array(1, dtype=np.int64)})
        self.assert_rejected(self.config(source), "no top-level 'params' subtree")

    def test_unknown_top_level_key_is_not_silently_discarded(self) -> None:
        source = self.save_tree(
            {
                "params": {"dense": {"kernel": np.ones((2, 2), dtype=np.float32)}},
                "mystery_state": np.ones(1, dtype=np.float32),
            }
        )
        self.assert_rejected(self.config(source), "'mystery_state'")

    def test_garbage_directory_is_rejected(self) -> None:
        junk = self.directory / "junk"
        junk.mkdir()
        (junk / "notes.txt").write_text("not a checkpoint", "utf-8")
        self.assert_rejected(self.config(junk), "could not be restored")

    def test_runtime_budget_is_enforced(self) -> None:
        source = self.save_tree(
            {"params": {"dense": {"kernel": np.ones((2, 2), dtype=np.float32)}}}
        )
        budgets = recordlib.default_budgets()
        budgets["max_runtime_ns"] = 1
        self.assert_rejected(
            self.config(source, budgets=budgets), "runtime budget exceeded"
        )


if __name__ == "__main__":
    unittest.main()
