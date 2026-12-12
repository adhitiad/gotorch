package interop

// Task41CompatibilityMatrix mengembalikan record matriks TASK_43 untuk
// kombinasi TASK_41 yang terverifikasi (T43.0). Record terurut mengikuti
// kunci kombinasi CompatibilityMatrix.Validate. Level forum dibatasi oleh
// bukti yang benar-benar ada: GPTQ/AWQ/EXL2 pada L4 (forward terpin vs
// model dasar terakit; L5 tidak diklaim karena paritas token-ID tokenizer
// Qwen tidak teruji oleh parser GoTorch), FP8/MXFP4/NVFP4 pada L2
// (dekode tensor terverifikasi; assembly tidak diklaim). VerifiedAt adalah
// revisi sumber tempat bukti test lulus (commit TASK_41 dcb5ae1).
func Task41CompatibilityMatrix() CompatibilityMatrix {
	const (
		platform   = "windows/amd64"
		backend    = "purego-cpu"
		reviewDate = "2026-12-12"
		verifiedAt = "dcb5ae1"
	)
	return CompatibilityMatrix{
		SchemaVersion: CompatibilityMatrixSchemaVersion,
		Records: []CompatibilityRecord{
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "awq-gemm-qwen",
				Architecture: "qwen2", ModelRevision: "db09cd27ead7fee40cdee309693cf83601b9c899",
				Tokenizer:   "qwen2-tokenizer.json (ids via independent BPE; Go parser subset not parity-tested)",
				TensorDType: "safetensors:I32/F16->float32", Quantization: "awq-4bit-group128-gemm-zeropoint",
				Backend: backend + "-dequantized-f32", Platform: platform,
				SupportLevel: InteropL4InferenceExecuted, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.2.md",
					"src/interop/quantized_pinned_assembly_test.go:TestPinnedQuantizedAssemblyForwardParity",
					"src/interop/quantized_pinned_awq_test.go:TestPinnedAWQFixtureQualification",
				},
				Limitations: "Single-file checkpoint; dequantized fallback (no packed kernel); AWQ weights require the checkpoint folded norms; logit corr 0.974 vs assembled BF16 base",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "exl2-0.2.4-cgus",
				Architecture: "qwen2", ModelRevision: "658760235749b52278d7dbc7523626b6dd32fc8c",
				Tokenizer:   "qwen2-tokenizer.json (ids via independent BPE; Go parser subset not parity-tested)",
				TensorDType: "safetensors:I32/I16/F16->float32", Quantization: "exl2-variable-bit-qgroups-derived",
				Backend: backend + "-dequantized-f32", Platform: platform,
				SupportLevel: InteropL4InferenceExecuted, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.2.md",
					"src/interop/quantized_pinned_assembly_test.go:TestPinnedQuantizedAssemblyForwardParity",
					"src/interop/quantized_pinned_exl2_test.go:TestPinnedEXL2FixtureQualification",
				},
				Limitations: "Single-file checkpoint; dequantized fallback (no packed kernel); group sizes derived exactly from q_groups (non-divisible derivations rejected); logit corr 0.976 vs assembled BF16 base",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "fp8-e4m3fn-ocp",
				Architecture: "any-tensor-level", ModelRevision: "fixture:ocp-fp8-spec-bytes",
				Tokenizer: "n/a-tensor-level", TensorDType: "safetensors:F8_E4M3->uint8",
				Quantization: "fp8-e4m3fn-scalar-scale", Backend: backend + "-reference-decode", Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.6.md",
					"src/quantization/fp8_test.go:TestDecodeFP8AgainstTorchGolden",
				},
				Limitations: "Reference decode only; no assembly or execution claim; no generic FP8 dtype",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "fp8-e5m2-ocp",
				Architecture: "any-tensor-level", ModelRevision: "fixture:ocp-fp8-spec-bytes",
				Tokenizer: "n/a-tensor-level", TensorDType: "safetensors:F8_E5M2->uint8",
				Quantization: "fp8-e5m2-scalar-scale", Backend: backend + "-reference-decode", Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.6.md",
					"src/quantization/fp8_test.go:TestDecodeFP8AgainstTorchGolden",
				},
				Limitations: "Reference decode only; no assembly or execution claim; no generic FP8 dtype",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "gptq-int4-qwen",
				Architecture: "qwen2", ModelRevision: "c34a4a91629f09f73a285f32dbd26106b033c654",
				Tokenizer:   "qwen2-tokenizer.json (ids via independent BPE; Go parser subset not parity-tested)",
				TensorDType: "safetensors:I32/F16->float32", Quantization: "gptq-4bit-group128-sym-qzeros-output-packed",
				Backend: backend + "-dequantized-f32", Platform: platform,
				SupportLevel: InteropL4InferenceExecuted, EvidenceKind: CompatibilityEvidenceReferenceParity,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.2.md",
					"src/interop/quantized_pinned_assembly_test.go:TestPinnedQuantizedAssemblyForwardParity",
					"src/interop/quantized_pinned_gptq_test.go:TestPinnedGPTQFixtureQualification",
				},
				Limitations: "Single-file checkpoint; dequantized fallback (no packed kernel); logit corr 0.971 vs assembled BF16 base",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "mxfp4-ocp",
				Architecture: "any-tensor-level", ModelRevision: "fixture:ocp-mx-spec-bytes",
				Tokenizer: "n/a-tensor-level", TensorDType: "safetensors:U8-packed",
				Quantization: "mxfp4-e2m1-e8m0-block32", Backend: backend + "-reference-decode", Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.6.md",
					"src/quantization/mxfp4_test.go:TestDequantizeMXFP4WeightGolden",
				},
				Limitations: "Reference decode only; no assembly or execution claim; distinct from TASK_4 blocked FP4",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
			{
				Format: ArtifactFormatSafetensors, ProducerVersion: "nvfp4-nvidia",
				Architecture: "any-tensor-level", ModelRevision: "fixture:nvfp4-spec-bytes",
				Tokenizer: "n/a-tensor-level", TensorDType: "safetensors:U8-packed",
				Quantization: "nvfp4-e2m1-e4m3micro16-global", Backend: backend + "-reference-decode", Platform: platform,
				SupportLevel: InteropL2TensorDataLoaded, EvidenceKind: CompatibilityEvidenceMeasured,
				Evidence: []string{
					"docs/internal/audit/TASK_41_AUDIT_T41.6.md",
					"src/quantization/nvfp4_test.go:TestDequantizeNVFP4WeightGolden",
				},
				Limitations: "Reference decode only; hardware execution not claimed pending device evidence",
				ReviewDate:  reviewDate, VerifiedAt: verifiedAt,
			},
		},
	}
}
