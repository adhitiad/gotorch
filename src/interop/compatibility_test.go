package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestCompatibilityMatrixIsValidAndVersioned(t *testing.T) {
	if err := ValidateMatrix(); err != nil {
		t.Fatalf("ValidateMatrix: %v", err)
	}
	summary := Summary()
	if summary.Version != CompatibilityMatrixVersion {
		t.Fatalf("summary version = %d, want %d", summary.Version, CompatibilityMatrixVersion)
	}
	if summary.Operators != len(Operators()) || summary.DTypes != len(DTypes()) {
		t.Fatalf("summary counts = %+v, want %d operators and %d dtypes", summary, len(Operators()), len(DTypes()))
	}
}

func TestOperatorLookupAndValidation(t *testing.T) {
	entry, ok := LookupOperator("Add", 13)
	if !ok {
		t.Fatal("Add at opset 13 should be declared")
	}
	if entry.GoTorchOp == "" || entry.Status != StatusExperimental {
		t.Fatalf("unexpected Add entry: %+v", entry)
	}
	if _, ok := LookupOperator("Add", 6); ok {
		t.Fatal("Add below minimum opset should not be declared")
	}
	if _, ok := LookupOperator("Unknown", 13); ok {
		t.Fatal("unknown operator should not be declared")
	}

	if err := ValidateOperator("MatMul", 13, dtype.Float32); err != nil {
		t.Fatalf("ValidateOperator(MatMul, float32): %v", err)
	}
	if err := ValidateOperator("MatMul", 8, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unsupported opset error = %v, want ErrUnsupportedOperation", err)
	}
	if err := ValidateOperator("MatMul", 13, dtype.Int32); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("unsupported dtype error = %v, want ErrUnsupportedDType", err)
	}
	if err := ValidateOperator("Unknown", 13, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown operator error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestOperatorMatrixReturnsIndependentCopies(t *testing.T) {
	first := Operators()
	if len(first) == 0 {
		t.Fatal("operator matrix must not be empty")
	}
	first[0].ONNXOp = "Mutated"
	first[0].DTypes[0] = dtype.Int64

	second := Operators()
	if second[0].ONNXOp == "Mutated" || second[0].DTypes[0] == dtype.Int64 {
		t.Fatal("Operators returned mutable matrix state")
	}
}

func TestDTypeLookupAndValidation(t *testing.T) {
	entry, ok := LookupDType(FormatSafetensors, "BF16")
	if !ok || entry.DType != dtype.BFloat16 {
		t.Fatalf("safetensors BF16 entry = %+v, found=%t", entry, ok)
	}
	if err := ValidateDType(FormatSafetensors, "F32"); err != nil {
		t.Fatalf("ValidateDType(F32): %v", err)
	}
	// FP8 tokens admitted as uint8 storage since T41.6 (no generic FP8 dtype).
	if entry, ok := LookupDType(FormatONNX, "FLOAT8E4M3FN"); !ok || entry.DType != dtype.Uint8 || entry.Status == StatusUnsupported {
		t.Fatalf("ONNX FLOAT8E4M3FN entry = %+v found=%t, want uint8 experimental storage", entry, ok)
	}
	if err := ValidateDType(FormatONNX, "FLOAT8E4M3FN"); err != nil {
		t.Fatalf("ValidateDType(FLOAT8E4M3FN): %v", err)
	}
	if err := ValidateDType(FormatONNX, "COMPLEX64"); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("unsupported ONNX dtype error = %v, want ErrUnsupportedDType", err)
	}
	if err := ValidateDType(FormatHuggingFace, "auto"); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("Hugging Face auto error = %v, want ErrUnsupportedDType", err)
	}
	if err := ValidateDType(FormatSafetensors, "UNKNOWN"); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("unknown dtype error = %v, want ErrUnsupportedDType", err)
	}
	if err := ValidateDType(Format("unknown"), "F32"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unknown format error = %v, want ErrInvalidArgument", err)
	}
}

func TestDTypeMatrixReturnsIndependentCopies(t *testing.T) {
	first := DTypes()
	if len(first) == 0 {
		t.Fatal("dtype matrix must not be empty")
	}
	first[0].Name = "Mutated"
	first[0].DType = dtype.Int64

	second := DTypes()
	if second[0].Name == "Mutated" || second[0].DType == dtype.Int64 {
		t.Fatal("DTypes returned mutable matrix state")
	}
}

func TestFormatAndStatusValidation(t *testing.T) {
	for _, format := range []Format{FormatONNX, FormatSafetensors, FormatNative, FormatHuggingFace} {
		if err := format.Validate(); err != nil {
			t.Fatalf("Validate(%s): %v", format, err)
		}
	}
	if err := Format("bad").Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid format error = %v, want ErrInvalidArgument", err)
	}
	for _, status := range []SupportStatus{StatusPlanned, StatusExperimental, StatusSupported, StatusUnsupported} {
		if err := status.Validate(); err != nil {
			t.Fatalf("Validate(%s): %v", status, err)
		}
	}
	if err := SupportStatus(0).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid status error = %v, want ErrInvalidArgument", err)
	}
}

func TestOperatorEntryValidationRejectsBadDefinitions(t *testing.T) {
	valid := OperatorMapping{
		ONNXOp: "Add", MinOpset: 7, GoTorchOp: "add", Status: StatusPlanned, DTypes: []dtype.DType{dtype.Float32},
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid entry rejected: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*OperatorMapping)
	}{
		{"name", func(m *OperatorMapping) { m.ONNXOp = "" }},
		{"min opset", func(m *OperatorMapping) { m.MinOpset = 0 }},
		{"range", func(m *OperatorMapping) { m.MinOpset, m.MaxOpset = 13, 7 }},
		{"gotorch op", func(m *OperatorMapping) { m.GoTorchOp = "" }},
		{"status", func(m *OperatorMapping) { m.Status = 0 }},
		{"dtypes", func(m *OperatorMapping) { m.DTypes = nil }},
		{"invalid dtype", func(m *OperatorMapping) { m.DTypes = []dtype.DType{dtype.Invalid} }},
		{"duplicate dtype", func(m *OperatorMapping) { m.DTypes = []dtype.DType{dtype.Float32, dtype.Float32} }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			entry := valid
			entry.DTypes = append([]dtype.DType(nil), valid.DTypes...)
			tc.mutate(&entry)
			if err := entry.Validate(); !errors.Is(err, errs.ErrInvalidArgument) && !errors.Is(err, errs.ErrUnsupportedDType) {
				t.Fatalf("entry validation error = %v", err)
			}
		})
	}
}
