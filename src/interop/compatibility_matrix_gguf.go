package interop

import "sort"

// GGUFCompatibilityMatrix mengembalikan record matriks TASK_43 untuk GGUF
// yang benar-benar berbukti di repo ini. Baris L4 menunjuk fixture checkpoint
// nyata yang terpin (repo @ commit, SHA-256 di tes), dan baris L1 mencatat tipe
// tensor di luar registry yang hanya divalidasi metadatanya lalu ditolak saat
// decode. Tidak ada klaim L5: paritas numerik executor terhadap referensi
// independen tidak diukur untuk baris ini.
func GGUFCompatibilityMatrix() CompatibilityMatrix {
	matrix := CompatibilityMatrix{
		SchemaVersion: CompatibilityMatrixSchemaVersion,
		Records: []CompatibilityRecord{
			{
				Format:          ArtifactFormatGGUF,
				ProducerVersion: "gguf-v2..v3",
				Architecture:    "qwen2",
				ModelRevision:   "9217f5db79a29953eb74d5343926648285ec7e67",
				Tokenizer:       "qwen2-gguf-bpe",
				TensorDType:     "gguf:Q4_0/F32/Q8_0->float32",
				Quantization:    "ggml-q4_0-mixed",
				Backend:         "purego-cpu-incremental-kv",
				Platform:        "windows/amd64",
				SupportLevel:    InteropL4InferenceExecuted,
				EvidenceKind:    CompatibilityEvidenceMeasured,
				Evidence: []string{
					"docs/internal/audit/TASK_30_AUDIT_T30.0.md",
					"docs/public/guides/MODEL_INTEROP.md",
					"src/inference/gguf_qual_test.go:TestGGUFRealCheckpointQualification",
				},
				Limitations: "Env-gated qualification (not CI); Qwen2.5-0.5B-Instruct q4_0 (Apache-2.0) pinned by commit and SHA-256; greedy tokens matched the pinned Ollama/llama.cpp reference on recorded prompts; eager F32 decode is slow; no L5 executor parity claim",
				ReviewDate:  "2026-12-18",
				VerifiedAt:  "ed03022",
			},
			{
				Format:            ArtifactFormatGGUF,
				ProducerVersion:   "gguf-v2..v3",
				Architecture:      "any",
				ModelRevision:     "fixture:ggml-registry",
				Tokenizer:         "n/a-tensor-level",
				TensorDType:       "gguf:K-quant(IQ etc)",
				Quantization:      "ggml-kquant-unsupported",
				Backend:           "purego-cpu-parse-only",
				Platform:          "windows/amd64",
				SupportLevel:      InteropL1MetadataValidated,
				EvidenceKind:      CompatibilityEvidenceMeasured,
				UnsupportedReason: "K-quant types other than Q6_K and IQ-family types are size-registered only; decode rejects them explicitly",
				Evidence: []string{
					"docs/public/guides/MODEL_INTEROP.md",
					"src/interop/gguf_test.go",
				},
				Limitations: "Metadata parse/enumeration only; no tensor decode, assembly or execution claim for these types",
				ReviewDate:  "2026-12-18",
				VerifiedAt:  "ed03022",
			},
		},
	}
	sort.Slice(matrix.Records, func(i, j int) bool {
		return matrix.Records[i].key() < matrix.Records[j].key()
	})
	return matrix
}
