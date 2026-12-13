package interop

// CorpusCompatibilityMatrix mengembalikan record matriks TASK_43 untuk
// kombinasi tingkat tensor yang dibuktikan korpus fixture T43.1 dan suite
// conformance/paritas T43.2. Setiap format terdaftar TASK_38 mendapat satu
// record L2 (data tensor termuat: kunci/bentuk/dtype/nilai terverifikasi
// terhadap fixture terpin), dan setiap checkpoint hasil migrasi TASK_40
// mendapat record L2 tersendiri dengan producer/revisi persis dari korpus
// T43.1. Tidak ada record di sini yang mengklaim assembly model (L3),
// paritas referensi token (L5), eksekusi teroptimasi (L6), atau kompatibilitas
// training (L7). VerifiedAt adalah token historis dari pohon kerja saat
// bukti T43.2 pertama dikumpulkan (2026-12-13, sebelum commit 353b197).
func CorpusCompatibilityMatrix() CompatibilityMatrix {
	const (
		platform      = "windows/amd64"
		backend       = "purego-cpu"
		reviewDate    = "2026-12-13"
		verifiedAt    = "working-tree-2026-12-13"
		architecture  = "any-tensor-level"
		tokenizerNA   = "n/a-tensor-level"
		corpusRevisor = "synthetic:gotorch-fixture-gen-1"
	)
	corpusEvidence := func() []string {
		return []string{
			"src/interop/conformance_corpus_t43_test.go:TestT43CorpusAdapterConformance",
			"src/interop/tensor_parity_t43_test.go:TestT43CorpusTensorParity",
		}
	}
	return CompatibilityMatrix{
		SchemaVersion: CompatibilityMatrixSchemaVersion,
		Records: []CompatibilityRecord{
			{
				Format: ArtifactFormatGGUF, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "gguf:F32", Quantization: "none-f32-storage",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence:    corpusEvidence(),
				Limitations: "Corpus tiny-v3 F32 tensor only; the decodable GGML subset and real-checkpoint parity are separate scopes",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatNative, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "native:float32-state", Quantization: "none",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence:    corpusEvidence(),
				Limitations: "The native adapter publishes no canonical TensorManifest; parity is over StateDict tensor reads, and header digests gate opening",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatNPY, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "npy:<f4,<f8", Quantization: "none",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence:    corpusEvidence(),
				Limitations: "Documented NumPy subset only (majors 1..3); object, structured, string and datetime descriptors are rejected; read-only format",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatNPZ, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "npz:<f4,<i4", Quantization: "none",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence:    corpusEvidence(),
				Limitations: "Explicit npz override plus plain .npy entries under a decompression budget only; a generic zip without .npy entries stays ambiguous; read-only format",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatONNX, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "onnx:F32-raw-initializer", Quantization: "none",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence:    corpusEvidence(),
				Limitations: "Graph structure and initializer parity only; per-operator execution support is documented in MODEL_INTEROP and is not claimed by this row",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatRawManifest, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "raw:float32", Quantization: "none",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence:    corpusEvidence(),
				Limitations: "Explicit schema-1 manifest with per-file and per-tensor SHA-256 only; no suffix-based format detection",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "gotorch-fixture-gen-1",
				Architecture: architecture, ModelRevision: corpusRevisor, Tokenizer: tokenizerNA,
				TensorDType: "safetensors:F32,F16", Quantization: "none",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence: []string{
					"src/interop/conformance_corpus_t43_test.go:TestT43CorpusAdapterConformance",
					"src/interop/fixture_corpus_behavior_test.go:TestInteropFixtureCorpusAdapterBehavior",
					"src/interop/tensor_parity_t43_test.go:TestT43CorpusTensorParity",
				},
				Limitations: "Single-file corpus tensors and indexed-shard resolution only; decoder assembly claims live in separate matrix scopes",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "jax-0.12.1-orbax-flax",
				Architecture: "tiny-probe-fixture", ModelRevision: "synthetic:jax:tiny-jax-flax:13a33ef0dfa7", Tokenizer: tokenizerNA,
				TensorDType: "safetensors:F32,BF16", Quantization: "none-converted-raw-tensors",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"src/interop/framework_conversion_fixture_test.go:TestT403GoldenFrameworkCheckpointsMatchPinnedValues",
					"src/interop/tensor_parity_t43_test.go:TestT43MigrationManifestParity",
				},
				Limitations: "Converted tensor parity at probe-fixture scope only; params/ prefix mapping verified, training step skipped; no L3+ assembly or real-model parity claim",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "mlx-0.32.5-package",
				Architecture: "tiny-probe-fixture", ModelRevision: "synthetic:mlx:tiny-mlx:793e93a24bd8", Tokenizer: tokenizerNA,
				TensorDType: "safetensors:F32,F16,I64", Quantization: "none-converted-raw-tensors",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"src/interop/framework_conversion_fixture_test.go:TestT403GoldenFrameworkCheckpointsMatchPinnedValues",
					"src/interop/tensor_parity_t43_test.go:TestT43MigrationManifestParity",
				},
				Limitations: "Data-only package record; the fixture is synthetic-by-construction because no loadable MLX runtime exists on the reference host; no L3+ claim",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "pytorch-2.12.0-cpu-lightning-checkpoint",
				Architecture: "tiny-probe-fixture", ModelRevision: "synthetic:pytorch:tiny-training-checkpoint:ff256ddb88c7", Tokenizer: tokenizerNA,
				TensorDType: "safetensors:F32,BF16", Quantization: "none-converted-raw-tensors",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"src/interop/pytorch_conversion_fixture_test.go:TestT402GoldenPyTorchCheckpointsMatchPinnedValues",
					"src/interop/tensor_parity_t43_test.go:TestT43MigrationManifestParity",
				},
				Limitations: "Model-state tensors only; optimizer/scheduler/RNG keys are recorded as skipped; no training-resume or L3+ claim from this row",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "pytorch-2.12.0-cpu-state-dict",
				Architecture: "tiny-probe-fixture", ModelRevision: "synthetic:pytorch:tiny-state-dict:3982ffccd440", Tokenizer: tokenizerNA,
				TensorDType: "safetensors:F32,BF16", Quantization: "none-converted-raw-tensors",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"src/interop/pytorch_conversion_fixture_test.go:TestT402GoldenPyTorchCheckpointsMatchPinnedValues",
					"src/interop/tensor_parity_t43_test.go:TestT43MigrationManifestParity",
				},
				Limitations: "Tied embed/lm_head alias group (tied0) verified by equal payloads; no L3+ model assembly claim for real checkpoints",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "tensorflow-2.22.0-v2-bundle",
				Architecture: "tiny-probe-fixture", ModelRevision: "synthetic:tensorflow:tiny-tensorflow:3ad57b1dc845", Tokenizer: tokenizerNA,
				TensorDType: "safetensors:F32,BF16,I64", Quantization: "none-converted-raw-tensors",
				Backend: backend, Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"src/interop/framework_conversion_fixture_test.go:TestT403GoldenFrameworkCheckpointsMatchPinnedValues",
					"src/interop/tensor_parity_t43_test.go:TestT43MigrationManifestParity",
				},
				Limitations: "Suffix-strip and slash mapping verified; object graph and save_counter recorded as skipped; no L3+ assembly claim",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
		},
	}
}
