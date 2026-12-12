package interop

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// TestCompatibilityAuditOperatorMatrix verifies every declared ONNX operator in
// the matrix is reachable, valid, experimental, and restricted to float32/float64.
func TestCompatibilityAuditOperatorMatrix(t *testing.T) {
	ops := Operators()
	if len(ops) == 0 {
		t.Fatal("operator matrix must not be empty")
	}

	expectedOps := map[string]struct{}{
		"Add": {}, "Sub": {}, "Mul": {}, "Div": {}, "Neg": {}, "Exp": {}, "Log": {},
		"Relu": {}, "Sigmoid": {}, "Tanh": {}, "ReduceSum": {}, "ReduceMean": {},
		"Max": {}, "Min": {}, "ReduceMax": {}, "ReduceMin": {},
		"MatMul": {}, "Gemm": {}, "Reshape": {}, "Transpose": {}, "Softmax": {},
		"LogSoftmax": {}, "Concat": {}, "Conv": {}, "MaxPool": {}, "AveragePool": {},
		"LayerNorm": {}, "Gelu": {},
	}
	seen := make(map[string]struct{}, len(ops))
	for _, op := range ops {
		if err := op.Validate(); err != nil {
			t.Fatalf("operator %q validation: %v", op.ONNXOp, err)
		}
		if op.Status != StatusExperimental {
			t.Fatalf("operator %q status = %s, want experimental", op.ONNXOp, op.Status)
		}
		if len(op.DTypes) != 2 {
			t.Fatalf("operator %q dtypes = %v, want exactly float32/float64", op.ONNXOp, op.DTypes)
		}
		if !op.SupportsDType(dtype.Float32) || !op.SupportsDType(dtype.Float64) {
			t.Fatalf("operator %q must support float32 and float64", op.ONNXOp)
		}
		if _, ok := seen[op.ONNXOp]; ok {
			t.Fatalf("duplicate operator %q", op.ONNXOp)
		}
		seen[op.ONNXOp] = struct{}{}
	}
	if len(seen) != len(expectedOps) {
		t.Fatalf("operator matrix has %d entries, want %d", len(seen), len(expectedOps))
	}
	for name := range expectedOps {
		if _, ok := seen[name]; !ok {
			t.Fatalf("expected operator %q missing from matrix", name)
		}
	}
	if err := ValidateMatrix(); err != nil {
		t.Fatalf("ValidateMatrix: %v", err)
	}
}

// TestCompatibilityAuditDTypeMatrix verifies every dtype mapping per format is
// reachable, valid, and has the expected conversion note.
func TestCompatibilityAuditDTypeMatrix(t *testing.T) {
	dtypes := DTypes()
	if len(dtypes) == 0 {
		t.Fatal("dtype matrix must not be empty")
	}

	byFormat := map[Format][]DTypeMapping{}
	for _, m := range dtypes {
		if err := m.Validate(); err != nil {
			t.Fatalf("dtype %s/%s validation: %v", m.Format, m.Name, err)
		}
		byFormat[m.Format] = append(byFormat[m.Format], m)
	}

	// ONNX must declare the standard numeric tokens plus explicitly rejected ones.
	onnxNames := map[string]struct{}{}
	for _, m := range byFormat[FormatONNX] {
		onnxNames[m.Name] = struct{}{}
	}
	for _, name := range []string{"FLOAT", "DOUBLE", "FLOAT16", "BFLOAT16", "BOOL",
		"INT8", "UINT8", "INT16", "UINT16", "INT32", "UINT32", "INT64", "UINT64",
		"COMPLEX64", "COMPLEX128", "STRING", "FLOAT8E4M3FN", "FLOAT8E5M2"} {
		if _, ok := onnxNames[name]; !ok {
			t.Fatalf("ONNX dtype %q missing from matrix", name)
		}
	}

	// Safetensors must declare its token set.
	safetensorNames := map[string]struct{}{}
	for _, m := range byFormat[FormatSafetensors] {
		safetensorNames[m.Name] = struct{}{}
	}
	for _, name := range []string{"BOOL", "U8", "I8", "I16", "U16", "I32", "U32",
		"I64", "U64", "F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2"} {
		if _, ok := safetensorNames[name]; !ok {
			t.Fatalf("Safetensors dtype %q missing from matrix", name)
		}
	}

	// Native must declare its dtype names.
	nativeNames := map[string]struct{}{}
	for _, m := range byFormat[FormatNative] {
		nativeNames[m.Name] = struct{}{}
	}
	for _, name := range []string{"bool", "int8", "int16", "int32", "int64",
		"uint8", "uint16", "uint32", "uint64", "float16", "bfloat16",
		"float32", "float64", "complex64", "complex128"} {
		if _, ok := nativeNames[name]; !ok {
			t.Fatalf("Native dtype %q missing from matrix", name)
		}
	}

	// Hugging Face must declare float16/bfloat16/float32/float64 and reject "auto".
	hfNames := map[string]struct{}{}
	for _, m := range byFormat[FormatHuggingFace] {
		hfNames[m.Name] = struct{}{}
	}
	for _, name := range []string{"float16", "bfloat16", "float32", "float64", "auto"} {
		if _, ok := hfNames[name]; !ok {
			t.Fatalf("Hugging Face dtype %q missing from matrix", name)
		}
	}
	autoEntry, ok := LookupDType(FormatHuggingFace, "auto")
	if !ok || autoEntry.Status != StatusUnsupported {
		t.Fatalf("Hugging Face dtype auto must be unsupported, got %+v", autoEntry)
	}

	// Unsupported entries may document a GoTorch dtype but must be marked
	// StatusUnsupported; every entry must pass its own Validate().
	for _, m := range dtypes {
		if m.Status == StatusUnsupported && !m.DType.Valid() && m.Conversion == "" {
			t.Fatalf("unsupported dtype %s/%s should document why it is unsupported", m.Format, m.Name)
		}
	}
}

// TestCompatibilityAuditHuggingFaceArchitectureMatrix verifies every declared
// Hugging Face architecture mapping is reachable and valid.
func TestCompatibilityAuditHuggingFaceArchitectureMatrix(t *testing.T) {
	archs := HuggingFaceArchitectures()
	if len(archs) == 0 {
		t.Fatal("Hugging Face architecture matrix must not be empty")
	}

	expected := map[string]SupportStatus{
		"llama":   StatusExperimental,
		"mistral": StatusExperimental,
		"qwen2":   StatusExperimental,
		"bert":    StatusPlanned,
		"gpt2":    StatusPlanned,
	}
	seen := make(map[string]struct{}, len(archs))
	for _, arch := range archs {
		if err := arch.Validate(); err != nil {
			t.Fatalf("architecture %q validation: %v", arch.ModelType, err)
		}
		wantStatus, ok := expected[arch.ModelType]
		if !ok {
			t.Fatalf("unexpected architecture %q", arch.ModelType)
		}
		if arch.Status != wantStatus {
			t.Fatalf("architecture %q status = %s, want %s", arch.ModelType, arch.Status, wantStatus)
		}
		if len(arch.DTypes) == 0 {
			t.Fatalf("architecture %q has no dtypes", arch.ModelType)
		}
		seen[arch.ModelType] = struct{}{}
	}
	if len(seen) != len(expected) {
		t.Fatalf("architecture matrix has %d entries, want %d", len(seen), len(expected))
	}

	// Planned architectures must be rejected by ValidateHuggingFaceArchitecture.
	for _, planned := range []string{"bert", "gpt2"} {
		if _, err := ValidateHuggingFaceArchitecture(planned, "X", dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("planned architecture %q should be rejected, got %v", planned, err)
		}
	}
}

// TestCompatibilityAuditSupportStatusConsistency verifies lookup returns match
// the global matrix and statuses are internally consistent.
func TestCompatibilityAuditSupportStatusConsistency(t *testing.T) {
	for _, op := range Operators() {
		got, ok := LookupOperator(op.ONNXOp, op.MinOpset)
		if !ok {
			t.Fatalf("operator %q at min opset not lookupable", op.ONNXOp)
		}
		if got.ONNXOp != op.ONNXOp || got.GoTorchOp != op.GoTorchOp || got.Status != op.Status {
			t.Fatalf("LookupOperator(%q) does not match matrix entry", op.ONNXOp)
		}
	}
	for _, m := range DTypes() {
		got, ok := LookupDType(m.Format, m.Name)
		if !ok {
			t.Fatalf("dtype %s/%s not lookupable", m.Format, m.Name)
		}
		if got.Name != m.Name || got.DType != m.DType || got.Status != m.Status {
			t.Fatalf("LookupDType(%s,%s) does not match matrix entry", m.Format, m.Name)
		}
	}
	for _, arch := range HuggingFaceArchitectures() {
		got, ok := LookupHuggingFaceArchitecture(arch.ModelType)
		if !ok {
			t.Fatalf("architecture %q not lookupable", arch.ModelType)
		}
		if got.GoTorchArch != arch.GoTorchArch || got.Status != arch.Status {
			t.Fatalf("LookupHuggingFaceArchitecture(%q) does not match matrix entry", arch.ModelType)
		}
	}

	// Invalid status zero value must be rejected.
	if err := SupportStatus(0).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero SupportStatus must be invalid, got %v", err)
	}
}

// TestCompatibilityAuditNoPickleUnpickleInCore enforces the T11.4 guardrail:
// core interop must not deserialize arbitrary pickle / torch artifacts. We scan
// non-comment source lines for actual gob imports or pickle/torch load call
// sites. The explicit rejection of .pt/.pth/.bin/.pkl extensions in
// CheckWeightSourceSupported is expected and is not a violation.
func TestCompatibilityAuditNoPickleUnpickleInCore(t *testing.T) {
	pkgDir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	entries, err := os.ReadDir(pkgDir)
	if err != nil {
		t.Fatalf("read dir %q: %v", pkgDir, err)
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") {
			continue
		}
		if strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		path := filepath.Join(pkgDir, entry.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %q: %v", path, err)
		}
		for _, line := range strings.Split(string(data), "\n") {
			trimmed := strings.TrimSpace(line)
			if trimmed == "" || strings.HasPrefix(trimmed, "//") {
				continue
			}
			if idx := strings.Index(trimmed, "//"); idx >= 0 {
				trimmed = strings.TrimSpace(trimmed[:idx])
			}
			lower := strings.ToLower(trimmed)
			// Skip the explicit extension rejection list in CheckWeightSourceSupported.
			if strings.Contains(lower, ".pt") || strings.Contains(lower, ".pth") ||
				strings.Contains(lower, ".bin") || strings.Contains(lower, ".pkl") ||
				strings.Contains(lower, ".pickle") || strings.Contains(lower, ".ckpt") {
				continue
			}
			for _, token := range []string{"encoding/gob", "gob.newdecoder", "torch.load", "pickle.load", "unpickle"} {
				if strings.Contains(lower, token) {
					t.Fatalf("file %q line %q contains forbidden token %q (pickle/torch unpickle boundary)", entry.Name(), line, token)
				}
			}
		}
	}
}

// TestCompatibilityAuditResourceLimitsPreserved verifies Safetensors and Native
// limits are enforced (ONNX limits are covered by parity_limits_test.go).
func TestCompatibilityAuditResourceLimitsPreserved(t *testing.T) {
	// Safetensors: truncated payload must be rejected.
	header := `{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`
	var prefix [8]byte
	binary.LittleEndian.PutUint64(prefix[:], uint64(len(header)))
	data := append(prefix[:], []byte(header)...)
	data = append(data, float32Raw(2, 3)...)
	if _, err := ParseSafetensors(data[:len(data)-1], DefaultSafetensorsLimits()); err == nil {
		t.Fatal("truncated safetensors payload was accepted")
	}

	// Safetensors: file over limit must be rejected.
	tinyLimits := DefaultSafetensorsLimits()
	tinyLimits.MaxFileBytes = int64(len(data) - 1)
	tinyLimits.MaxHeaderBytes = int64(len(header) + 8)
	if tinyLimits.MaxHeaderBytes > tinyLimits.MaxFileBytes {
		tinyLimits.MaxHeaderBytes = tinyLimits.MaxFileBytes
	}
	if _, err := ParseSafetensors(data, tinyLimits); !IsResourceLimit(err) {
		t.Fatalf("oversized safetensors file error = %v, want resource limit", err)
	}

	// Native: digest mismatch must be rejected.
	nativeData := goldenNativeBytes(t)
	nativeData[len(nativeData)-1] ^= 0xff
	if _, err := ParseNative(nativeData, DefaultNativeLimits()); err == nil {
		t.Fatal("corrupt native payload was accepted")
	}
}

// TestCompatibilityAuditDefensiveCopies verifies matrix accessors return copies.
func TestCompatibilityAuditDefensiveCopies(t *testing.T) {
	ops := Operators()
	if len(ops) == 0 {
		t.Fatal("operator matrix must not be empty")
	}
	ops[0].ONNXOp = "Mutated"
	ops[0].DTypes[0] = dtype.Int64
	second := Operators()
	if second[0].ONNXOp == "Mutated" || second[0].DTypes[0] == dtype.Int64 {
		t.Fatal("Operators returned mutable matrix state")
	}

	dtypes := DTypes()
	if len(dtypes) == 0 {
		t.Fatal("dtype matrix must not be empty")
	}
	dtypes[0].Name = "Mutated"
	dtypesCopy := DTypes()
	if dtypesCopy[0].Name == "Mutated" {
		t.Fatal("DTypes returned mutable matrix state")
	}

	archs := HuggingFaceArchitectures()
	if len(archs) == 0 {
		t.Fatal("architecture matrix must not be empty")
	}
	archs[0].ModelType = "Mutated"
	secondArch := HuggingFaceArchitectures()
	if secondArch[0].ModelType == "Mutated" {
		t.Fatal("HuggingFaceArchitectures returned mutable matrix state")
	}
}

// TestCompatibilityAuditManifestV1Rejected verifies manifest version 1 is rejected.
func TestCompatibilityAuditManifestV1Rejected(t *testing.T) {
	v1 := `{"manifest_version": 1, "matrix_version": 2, "architecture": "llama", "status": "experimental", "config": {"format": "huggingface", "version": 1}, "tokenizer": {"format": "json", "assets": ["vocab.json"]}, "weights": {"format": "safetensors", "layout": "sharded", "index_version": 1}, "dtypes": [{"format": "safetensors", "name": "F32"}], "operations": [{"name": "Add", "opset": 13}], "parity": {"config": true, "tokenizer": true, "weights": true, "dtype": true, "inference": true}, "fixtures": []}`
	if _, err := ParseModelCompatibilityManifest([]byte(v1), DefaultManifestLimits()); err == nil {
		t.Fatal("manifest version 1 was accepted, want rejection")
	}
}

// TestCompatibilityAuditFiveLevelsAreSeparate verifies the five compatibility
// levels are distinct concepts (status labels are contracts).
func TestCompatibilityAuditFiveLevelsAreSeparate(t *testing.T) {
	for _, status := range []SupportStatus{StatusPlanned, StatusExperimental, StatusSupported, StatusUnsupported} {
		if err := status.Validate(); err != nil {
			t.Fatalf("status %s must be valid: %v", status, err)
		}
	}
	if StatusPlanned == StatusSupported || StatusExperimental == StatusSupported {
		t.Fatal("planned/experimental must not equal supported")
	}
}

// TestCompatibilityAuditNoArbitraryPtLoading verifies weight sources other than
// Safetensors are rejected by the loader path.
func TestCompatibilityAuditNoArbitraryPtLoading(t *testing.T) {
	dir := t.TempDir()
	ptPath := filepath.Join(dir, "model.pt")
	if err := os.WriteFile(ptPath, []byte("not a safetensors file"), 0o600); err != nil {
		t.Fatalf("write pt: %v", err)
	}
	if err := CheckWeightSourceSupported(ptPath); err == nil {
		t.Fatal(".pt file was accepted as a weight source")
	}
}
