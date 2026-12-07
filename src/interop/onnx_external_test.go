package interop

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// onnxExternalInitializer membangun TensorProto dengan data eksternal
// mengikuti penomoran field pada onnx_tensor.go paket ini (external_data=13,
// data_location=14, offset=15).
func onnxExternalInitializer(name string, dims []int64, elemType uint64, entries [][2]string, offsetField *int64) []byte {
	value := make([]byte, 0)
	for _, dim := range dims {
		value = append(value, pbVarint(1, uint64(dim))...)
	}
	value = append(value, pbVarint(2, elemType)...)
	value = append(value, pbString(4, name)...)
	for _, entry := range entries {
		entryMsg := append(pbString(1, entry[0]), pbString(2, entry[1])...)
		value = append(value, pbMessage(13, entryMsg)...)
	}
	value = append(value, pbVarint(14, 1)...) // data_location = EXTERNAL
	if offsetField != nil {
		value = append(value, pbVarint(15, uint64(*offsetField))...)
	}
	return value
}

func onnxExternalModelBytes(initializer []byte) []byte {
	return onnxModelBytes(8, 13, onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("add", "Add", []string{"x", "w"}, []string{"y"})},
		[][]byte{initializer},
	))
}

func externalAllowedLimits() ONNXLimits {
	limits := DefaultONNXLimits()
	limits.AllowExternalData = true
	return limits
}

func writeExternalWeights(t *testing.T, dir string, payload []byte) string {
	t.Helper()
	path := filepath.Join(dir, "w.bin")
	if err := os.WriteFile(path, payload, 0o600); err != nil {
		t.Fatalf("write external weights: %v", err)
	}
	return path
}

func TestParseONNXExternalDataRejectedWithoutBaseDir(t *testing.T) {
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", "w.bin"}}, nil)
	data := onnxExternalModelBytes(init)
	if _, err := ParseONNX(data, externalAllowedLimits()); err == nil {
		t.Fatal("external tensor accepted by in-memory ParseONNX without base dir")
	} else if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestParseONNXExternalDataRejectedWhenDisabled(t *testing.T) {
	dir := t.TempDir()
	writeExternalWeights(t, dir, float32Raw(2, 3))
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", "w.bin"}}, nil)
	data := onnxExternalModelBytes(init)
	if _, err := ParseONNXWithBaseDir(data, DefaultONNXLimits(), dir); err == nil {
		t.Fatal("external tensor accepted with AllowExternalData=false")
	} else if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestParseONNXExternalDataLoadsAndExecutes(t *testing.T) {
	dir := t.TempDir()
	writeExternalWeights(t, dir, float32Raw(2, 3))
	sum := sha256.Sum256(float32Raw(2, 3))
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
		{"offset", "0"},
		{"length", "8"},
		{"checksum", "sha256:" + hex.EncodeToString(sum[:])},
	}, nil)
	data := onnxExternalModelBytes(init)

	model, err := ParseONNXWithBaseDir(data, externalAllowedLimits(), dir)
	if err != nil {
		t.Fatalf("ParseONNXWithBaseDir: %v", err)
	}
	defer model.Close()

	w, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer(w): %v", err)
	}
	defer w.Close()
	vals, err := tensor.Read[float32](w)
	if err != nil {
		t.Fatalf("Read w: %v", err)
	}
	if len(vals) != 2 || vals[0] != 2 || vals[1] != 3 {
		t.Fatalf("external w values = %v, want [2 3]", vals)
	}

	executor, err := NewONNXExecutor(model, compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatalf("NewONNXExecutor: %v", err)
	}
	defer executor.Close()
	x := mustTensorF32(t, []float32{10, 20}, 2)
	defer x.Close()
	outputs, err := executor.Run(context.Background(), map[string]*tensor.Tensor{"x": x})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	got, err := tensor.Read[float32](outputs["y"])
	if err != nil {
		t.Fatalf("Read y: %v", err)
	}
	if got[0] != 12 || got[1] != 23 {
		t.Fatalf("y = %v, want [12 23]", got)
	}
}

func TestParseONNXExternalDataOffsetFieldAndEntry(t *testing.T) {
	dir := t.TempDir()
	// Prefix 4 byte sampah, lalu payload float32 [2,3] pada offset 4.
	payload := append([]byte{0xDE, 0xAD, 0xBE, 0xEF}, float32Raw(2, 3)...)
	writeExternalWeights(t, dir, payload)

	// Varian entri "offset".
	initEntry := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
		{"offset", "4"},
	}, nil)
	model, err := ParseONNXWithBaseDir(onnxExternalModelBytes(initEntry), externalAllowedLimits(), dir)
	if err != nil {
		t.Fatalf("ParseONNXWithBaseDir (entry offset): %v", err)
	}
	w, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer(w): %v", err)
	}
	vals, err := tensor.Read[float32](w)
	if err != nil {
		t.Fatalf("Read w: %v", err)
	}
	_ = w.Close()
	_ = model.Close()
	if len(vals) != 2 || vals[0] != 2 || vals[1] != 3 {
		t.Fatalf("values with entry offset = %v, want [2 3]", vals)
	}

	// Varian field offset TensorProto (field 15).
	offset := int64(4)
	initField := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
	}, &offset)
	model2, err := ParseONNXWithBaseDir(onnxExternalModelBytes(initField), externalAllowedLimits(), dir)
	if err != nil {
		t.Fatalf("ParseONNXWithBaseDir (field offset): %v", err)
	}
	defer model2.Close()
	w2, err := model2.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer(w): %v", err)
	}
	defer w2.Close()
	vals2, err := tensor.Read[float32](w2)
	if err != nil {
		t.Fatalf("Read w: %v", err)
	}
	if len(vals2) != 2 || vals2[0] != 2 || vals2[1] != 3 {
		t.Fatalf("values with field offset = %v, want [2 3]", vals2)
	}
}

func TestParseONNXExternalDataRejectsTraversalAndAbsolute(t *testing.T) {
	dir := t.TempDir()
	cases := map[string]string{
		"dotdot":       "../evil.bin",
		"nested dwell": "sub/../../evil.bin",
		"absolute":     filepath.Join(dir, "w.bin"),
		"backslash":    `..\evil.bin`,
	}
	for name, location := range cases {
		t.Run(name, func(t *testing.T) {
			init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", location}}, nil)
			if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("location %q: got %v, want ErrInvalidArgument", location, err)
			}
		})
	}
}

func TestParseONNXExternalDataRejectsSymlinkEscape(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	outsidePath := filepath.Join(outside, "secret.bin")
	if err := os.WriteFile(outsidePath, float32Raw(2, 3), 0o600); err != nil {
		t.Fatalf("write outside file: %v", err)
	}
	linkPath := filepath.Join(dir, "link.bin")
	if err := os.Symlink(outsidePath, linkPath); err != nil {
		t.Skipf("symlink not available on this host: %v", err)
	}
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", "link.bin"}}, nil)
	if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("symlink escape: got %v, want ErrInvalidArgument", err)
	}
}

func TestParseONNXExternalDataChecksumMismatch(t *testing.T) {
	dir := t.TempDir()
	writeExternalWeights(t, dir, float32Raw(2, 3))
	badSum := sha256.Sum256([]byte("different payload"))
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
		{"checksum", hex.EncodeToString(badSum[:])},
	}, nil)
	if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("checksum mismatch: got %v, want ErrIntegrityMismatch", err)
	}
}

func TestParseONNXExternalDataRejectsBasepath(t *testing.T) {
	dir := t.TempDir()
	writeExternalWeights(t, dir, float32Raw(2, 3))
	// basepath yang mengalihkan resolusi harus ditolak eksplisit, bukan
	// diabaikan diam-diam.
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
		{"basepath", "/tmp/evil"},
	}, nil)
	if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("basepath redirect: got %v, want ErrUnsupportedOperation", err)
	}
	// basepath "." (direktori model itu sendiri) tetap diterima.
	initDot := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
		{"basepath", "."},
	}, nil)
	model, err := ParseONNXWithBaseDir(onnxExternalModelBytes(initDot), externalAllowedLimits(), dir)
	if err != nil {
		t.Fatalf("basepath dot: %v", err)
	}
	_ = model.Close()
}

func TestParseONNXExternalDataLengthMismatchAndLimits(t *testing.T) {
	dir := t.TempDir()
	writeExternalWeights(t, dir, float32Raw(2, 3))

	t.Run("length mismatch", func(t *testing.T) {
		init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
			{"location", "w.bin"},
			{"length", "4"},
		}, nil)
		if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("length mismatch: got %v, want ErrInvalidSerialization", err)
		}
	})
	t.Run("byte limit", func(t *testing.T) {
		limits := externalAllowedLimits()
		limits.MaxExternalDataBytes = 4
		init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", "w.bin"}}, nil)
		if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), limits, dir); !IsResourceLimit(err) {
			t.Fatalf("byte limit: got %v, want resource limit", err)
		}
	})
	t.Run("tensor count limit", func(t *testing.T) {
		limits := externalAllowedLimits()
		limits.MaxExternalTensors = 0 + 0 // will be overridden below; zero is invalid when allowed, so use validation path instead
		_ = limits
		// MaxExternalTensors=0 dengan AllowExternalData harus gagal validasi limits.
		if err := limits.Validate(); err == nil {
			t.Fatal("expected limits validation to reject zero MaxExternalTensors when external data allowed")
		}
	})
	t.Run("unknown key", func(t *testing.T) {
		init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
			{"location", "w.bin"},
			{"bogus_key", "x"},
		}, nil)
		if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("unknown key: got %v, want ErrUnsupportedOperation", err)
		}
	})
	t.Run("mixed inline and external", func(t *testing.T) {
		// Tensor dengan raw_data (field 5 nomor repo) sekaligus external harus ditolak.
		value := onnxRawInitializer("w", []int64{2}, 1, float32Raw(2, 3))
		entry := append(pbString(1, "location"), pbString(2, "w.bin")...)
		value = append(value, pbMessage(13, entry)...)
		value = append(value, pbVarint(14, 1)...)
		init := value
		if _, err := ParseONNXWithBaseDir(onnxExternalModelBytes(init), externalAllowedLimits(), dir); !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("mixed data: got %v, want ErrInvalidSerialization", err)
		}
	})
}

func TestImportONNXExternalData(t *testing.T) {
	dir := t.TempDir()
	writeExternalWeights(t, dir, float32Raw(2, 3))
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", "w.bin"}}, nil)
	modelPath := filepath.Join(dir, "model.onnx")
	if err := os.WriteFile(modelPath, onnxExternalModelBytes(init), 0o600); err != nil {
		t.Fatalf("write model: %v", err)
	}

	// Default limits (AllowExternalData=false) harus menolak.
	if _, err := ImportONNX(modelPath, DefaultONNXLimits()); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("ImportONNX default limits: got %v, want ErrUnsupportedOperation", err)
	}

	model, err := ImportONNX(modelPath, externalAllowedLimits())
	if err != nil {
		t.Fatalf("ImportONNX with external allowed: %v", err)
	}
	defer model.Close()
	w, err := model.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer(w): %v", err)
	}
	defer w.Close()
	vals, err := tensor.Read[float32](w)
	if err != nil {
		t.Fatalf("Read w: %v", err)
	}
	if len(vals) != 2 || vals[0] != 2 || vals[1] != 3 {
		t.Fatalf("imported external w = %v, want [2 3]", vals)
	}
	_ = dtype.Float32
}

// FuzzParseONNXExternalData memastikan penguraian model dengan tensor
// eksternal tidak pernah panic pada input arbitrer. Direktori basis adalah
// direktori paket; berkas w.bin tidak ada di sana sehingga jalur eksternal
// berakhir pada error baca, bukan panic.
func FuzzParseONNXExternalData(f *testing.F) {
	init := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{
		{"location", "w.bin"},
		{"offset", "0"},
		{"length", "8"},
	}, nil)
	valid := onnxExternalModelBytes(init)
	f.Add(valid)
	f.Add(valid[:len(valid)/2])
	f.Add([]byte{})
	f.Add([]byte{0xff, 0xff, 0xff})

	f.Fuzz(func(t *testing.T, data []byte) {
		limits := externalAllowedLimits()
		_, _ = ParseONNXWithBaseDir(data, limits, ".")
		_, _ = ParseONNX(data, limits)
	})
}
