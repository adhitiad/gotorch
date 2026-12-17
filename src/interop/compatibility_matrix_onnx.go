package interop

import (
	"sort"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
)

// ONNXCompatibilityMatrix menurunkan record kompatibilitas dari registry
// eksekusi ONNX tertutup (satu sumber kebenaran; tidak menambah operator).
// Setiap entri registry menghasilkan tepat satu record L4 dengan backend
// kernel yang benar-benar dieksekusi. Level L5 (paritas referensi per
// operator) tidak diklaim: record menyatakan batasnya secara eksplisit.
func ONNXCompatibilityMatrix() CompatibilityMatrix {
	const (
		platform   = "windows/amd64"
		reviewDate = "2026-12-17"
		verifiedAt = "d37fe06"
	)
	records := make([]CompatibilityRecord, 0, len(onnxExecutableRegistry))
	for _, op := range ExecutableOperators() {
		kernel := op.KernelName
		if op.KernelKind == ONNXKernelCompute {
			kernel = op.ComputeOp
		}
		quantization := "none"
		switch op.KernelKind {
		case ONNXKernelQDQQuantize, ONNXKernelQDQDequantize:
			quantization = "onnx-qdq"
		case ONNXKernelQOperator:
			quantization = "onnx-qoperator"
		}
		records = append(records, CompatibilityRecord{
			Format:          ArtifactFormatONNX,
			ProducerVersion: "onnx-opset-" + opsetLabel(op.MinOpset) + ".." + opsetLabel(op.MaxOpset),
			Architecture:    "onnx-graph",
			ModelRevision:   "registry:" + op.ONNXOp,
			Tokenizer:       "n/a-graph",
			TensorDType:     onnxTensorDTypeToken(op),
			Quantization:    quantization,
			Backend:         kernel,
			Platform:        platform,
			SupportLevel:    InteropL4InferenceExecuted,
			EvidenceKind:    CompatibilityEvidenceMeasured,
			Evidence: []string{
				"src/interop/onnx_execute_test.go",
				"src/interop/onnx_qop_test.go",
				"src/interop/onnx_registry.go",
				"src/interop/onnx_registry_test.go",
			},
			Limitations: "Closed executable registry entry; per-operator reference parity (L5) not claimed; platform evidence is a single row",
			ReviewDate:  reviewDate,
			VerifiedAt:  verifiedAt,
		})
	}
	sort.Slice(records, func(i, j int) bool { return records[i].key() < records[j].key() })
	return CompatibilityMatrix{SchemaVersion: CompatibilityMatrixSchemaVersion, Records: records}
}

func opsetLabel(opset int64) string {
	if opset == OpsetOpen {
		return "open"
	}
	return strconv.FormatInt(opset, 10)
}

// onnxTensorDTypeToken meringkas dtype input->output registry sebagai token
// data-safe (mis. "float32/float64->float32/float64").
func onnxTensorDTypeToken(op ONNXExecutableOp) string {
	join := func(values []dtype.DType) string {
		parts := make([]string, len(values))
		for i, value := range values {
			parts[i] = value.String()
		}
		return strings.Join(parts, "/")
	}
	return join(op.InputDTypes) + "->" + join(op.OutputDTypes)
}
