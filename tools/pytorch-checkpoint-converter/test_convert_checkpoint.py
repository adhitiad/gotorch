"""Test penolakan dan determinisme converter checkpoint (TASK_40 T40.2).

Jalankan dengan interpreter terpin:

    tools/pytorch-checkpoint-converter/.venv/Scripts/python -m unittest \
        discover -s tools/pytorch-checkpoint-converter -p 'test_*.py'

Test ini menguji kontrak negatif yang tidak dapat dibuktikan dari sisi Go:
deteksi dialek berbasis struktur, penolakan objek Python/kelas kustom,
optimizer, dtype dan storage yang tidak didukung, serta determinisme
keluaran.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import tempfile
import types
import unittest
import unittest.mock
import warnings
from pathlib import Path

import torch

import checkpoint_record as recordlib
import convert_checkpoint as converter


class TinyModule(torch.nn.Module):
    """Kelas kustom yang harus ditolak sebagai sumber konversi."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        return self.linear(value)


class OptimizerHolder:
    """Objek Python sembarang yang tidak boleh dikonversi."""

    def __init__(self) -> None:
        self.state = {"step": 3}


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
            "artifact_id": "tiny-model",
            "record_id": None,
            "producer": "pytorch",
            "producer_version": None,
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

    def save(self, value: object, name: str = "model.pt") -> Path:
        path = self.directory / name
        torch.save(value, path)
        return path

    def assert_rejected(self, config: converter.ConversionConfig, fragment: str) -> None:
        before = _snapshot(config.output)
        with self.assertRaises(
            (converter.ConversionError, recordlib.ConversionError)
        ) as raised:
            converter.run_conversion(config)
        self.assertIn(fragment, str(raised.exception))
        self.assertEqual(
            _snapshot(config.output),
            before,
            "a rejected conversion must not write or replace output",
        )


class DetectionAndTrustTest(ConverterTestCase):
    def test_extension_is_never_treated_as_format_evidence(self) -> None:
        source = self.save({"model.weight": torch.ones(2)}, "pytorch_model.bin")
        report = converter.run_conversion(self.config(source))
        self.assertEqual(report["dialect"], "torch_zip_state_dict")

    def test_garbage_bytes_are_rejected_regardless_of_extension(self) -> None:
        source = self.directory / "weights.safetensors"
        source.write_bytes(b"not a checkpoint")
        self.assert_rejected(self.config(source), "neither a torch zip archive nor a legacy pickle")

    def test_untrusted_trust_level_is_rejected(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        self.assert_rejected(
            self.config(source, trust_level="untrusted"), "is not accepted"
        )

    def test_missing_operator_acknowledgement_is_rejected(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        self.assert_rejected(self.config(source, acknowledged=False), "not an OS sandbox")

    def test_output_must_not_overwrite_source(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        self.assert_rejected(
            self.config(source, output=source), "must not overwrite the source"
        )

    def test_existing_output_requires_overwrite_flag(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        output = self.directory / "model.safetensors"
        output.write_bytes(b"stale")
        self.assert_rejected(
            self.config(source, overwrite=False), "already exists"
        )
        converter.run_conversion(self.config(source, overwrite=True))
        self.assertTrue(output.is_file())


class RejectionTest(ConverterTestCase):
    def test_module_object_is_rejected(self) -> None:
        source = self.save(TinyModule(), "full_model.pt")
        self.assert_rejected(self.config(source), "weights-only checkpoint")

    def test_arbitrary_python_object_is_rejected(self) -> None:
        source = self.save({"optimizer": OptimizerHolder()}, "optimizer.pt")
        self.assert_rejected(self.config(source), "weights-only checkpoint")

    def test_non_tensor_leaf_is_named_in_the_diagnostic(self) -> None:
        source = self.save(
            {"model.weight": torch.ones(2), "training_config": {"hidden": 4}}
        )
        self.assert_rejected(self.config(source), "'training_config'")

    def test_optimizer_state_dict_is_not_a_state_dict(self) -> None:
        parameter = torch.nn.Parameter(torch.ones(2))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        optimizer.zero_grad()
        parameter.sum().backward()
        optimizer.step()
        source = self.save(optimizer.state_dict(), "optimizer_state.pt")
        self.assert_rejected(self.config(source), "not a verified weights-only state dict")

    def test_training_checkpoint_with_unknown_key_is_not_silently_discarded(self) -> None:
        source = self.save(
            {
                "state_dict": {"model.weight": torch.ones(2)},
                "optimizer_states": [],
                "mystery_state": 5,
            }
        )
        self.assert_rejected(self.config(source), "'mystery_state'")

    def test_unsupported_dtype_is_rejected(self) -> None:
        source = self.save(
            {"model.weight": torch.ones(2, dtype=torch.float32), "model.scale": torch.ones(1, dtype=torch.float8_e4m3fn)}
        )
        self.assert_rejected(self.config(source), "without a supported")

    def test_sparse_storage_is_rejected(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sparse = torch.sparse_coo_tensor(
                torch.tensor([[0], [1]]),
                torch.tensor([1.0]),
                (2, 2),
                check_invariants=False,
            )
        source = self.save({"model.weight": sparse})
        self.assert_rejected(self.config(source), "not strided storage")

    def test_mismatched_dependency_lock_is_rejected(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        lock = self.directory / "requirements.lock"
        lock.write_text("torch==0.0.0\nsafetensors==0.7.0\nnumpy==2.4.6\n", "utf-8")
        self.assert_rejected(self.config(source, dependency_lock=lock), "does not match requirements.lock")


class ConversionResultTest(ConverterTestCase):
    def test_tied_weights_are_duplicated_and_recorded_as_aliases(self) -> None:
        shared = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        source = self.save(
            {
                "model.embed_tokens.weight": shared,
                "model.lm_head.weight": shared,
                "model.norm.weight": torch.ones(3),
            }
        )
        converter.run_conversion(self.config(source))
        record = _read_record(self.directory / "model.conversion.json")
        self.assertEqual(
            record["aliases"],
            [
                {
                    "alias_id": "tied0",
                    "tensors": ["model.embed_tokens.weight", "model.lm_head.weight"],
                }
            ],
        )
        names = [tensor["name"] for tensor in record["tensor_manifest"]["tensors"]]
        self.assertEqual(
            names,
            sorted(names),
            "tensor manifest must be sorted by name",
        )

    def test_training_checkpoint_reports_skipped_keys_and_strips_optimizer(self) -> None:
        source = self.save(
            {
                "state_dict": {
                    "model.weight": torch.ones(2),
                    "model.bias": torch.zeros(2),
                },
                "optimizer_states": [{"step": 1}],
                "lr_schedulers": [{"last_epoch": 1}],
                "epoch": 2,
                "rng_state": torch.zeros(2, dtype=torch.uint8),
            },
            "lightning.ckpt",
        )
        converter.run_conversion(self.config(source))
        record = _read_record(self.directory / "model.conversion.json")
        self.assertEqual(
            [entry["key"] for entry in record["skipped_keys"]],
            ["epoch", "lr_schedulers", "optimizer_states", "rng_state"],
        )
        self.assertEqual(
            [tensor["name"] for tensor in record["tensor_manifest"]["tensors"]],
            ["model.bias", "model.weight"],
        )

    def test_conversion_is_byte_deterministic(self) -> None:
        source = self.save(
            {
                "model.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                "model.scale": torch.tensor([1.5], dtype=torch.bfloat16),
            }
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


class SupplyChainOperationsTest(ConverterTestCase):
    """Kontrak operasional T40.4: budget ditegakkan, log tidak membocorkan payload."""

    def budgets_with(self, **overrides: int) -> dict:
        budgets = recordlib.default_budgets()
        budgets.update(overrides)
        return budgets

    def test_runtime_budget_is_enforced_before_loading(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        self.assert_rejected(
            self.config(source, budgets=self.budgets_with(max_runtime_ns=1)),
            "runtime budget exceeded",
        )

    def test_out_of_range_budgets_are_rejected_before_loading(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        for field, value in (
            ("max_runtime_ns", 25 * 60 * 60 * 10**9),
            ("max_output_files", 0),
            ("max_tensor_count", 0),
            ("max_source_bytes", 0),
        ):
            with self.subTest(field=field):
                self.assert_rejected(
                    self.config(source, budgets=self.budgets_with(**{field: value})),
                    f"budget {field}",
                )

    def test_insufficient_disk_space_is_rejected_before_writing(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        empty_disk = types.SimpleNamespace(total=1024, used=1024, free=0)
        with unittest.mock.patch.object(
            converter.shutil, "disk_usage", return_value=empty_disk
        ):
            self.assert_rejected(
                self.config(source), "insufficient disk space"
            )

    def test_record_must_not_overwrite_source(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        self.assert_rejected(
            self.config(source, record=source),
            "record must not overwrite the source",
        )

    def test_record_must_differ_from_output(self) -> None:
        source = self.save({"model.weight": torch.ones(2)})
        output = self.directory / "model.safetensors"
        self.assert_rejected(
            self.config(source, output=output, record=output),
            "record must differ from the output",
        )

    def _run_main(self, source: Path) -> tuple[int, str, str]:
        argv = [
            "--source", str(source),
            "--output", str(self.directory / "model.safetensors"),
            "--record", str(self.directory / "model.conversion.json"),
            "--artifact-id", "tiny-model",
            "--trust-level", "trusted_local",
            "--acknowledge-untrusted-input",
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = converter.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_diagnostics_never_print_leaf_values(self) -> None:
        secret = "SENTINEL-SECRET-9f27d1"
        source = self.save(
            {"model.weight": torch.ones(2), "api_key": secret}
        )
        code, stdout, stderr = self._run_main(source)
        self.assertEqual(code, 2)
        self.assertNotIn(secret, stdout)
        self.assertNotIn(secret, stderr)

    def test_success_report_never_prints_tensor_payload(self) -> None:
        sentinel = b"SENTINEL-PAYLOAD-41c2"
        payload = torch.tensor(list(sentinel * 8), dtype=torch.uint8)
        source = self.save({"model.weight": payload})
        code, stdout, stderr = self._run_main(source)
        self.assertEqual(code, 0)
        self.assertNotIn(sentinel.decode(), stdout)
        self.assertNotIn(sentinel.decode(), stderr)


def _snapshot(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return (False, "")
    return (True, sha256_file(path))


def _read_record(path: Path) -> dict:
    import json

    return json.loads(path.read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()
