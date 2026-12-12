package interop

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestSafetensorsFP8StorageAdmission adalah bukti admission token T41.6:
// berkas SafeTensors bertoken F8_E4M3/F8_E5M2 terbaca sebagai byte uint8
// utuh, lalu terdekode lewat format FP8 eksplisit di paket quantization.
func TestSafetensorsFP8StorageAdmission(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	// Writer GoTorch tidak menulis token FP8; tulis file manual via builder test.
	header := `{"w_e4m3":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[0,2]},"w_e5m2":{"dtype":"F8_E5M2","shape":[2],"data_offsets":[2,4]}}`
	data := buildSafetensorsBytes(header, []byte{0x38, 0x7E, 0x38, 0x7C})
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}

	parsed, err := ReadSafetensorsFile(path, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ReadSafetensorsFile FP8: %v", err)
	}
	raw, err := parsed.Tensor("w_e4m3")
	if err != nil {
		t.Fatalf("Tensor w_e4m3: %v", err)
	}
	defer raw.Close()
	metadata, err := raw.Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	if metadata.DType() != dtype.Uint8 {
		t.Fatalf("FP8 tensor dtype = %s, want uint8 storage", metadata.DType())
	}
	decoded, err := quantization.DequantizeFP8Weight(raw, 1.0, quantization.FP8E4M3FN)
	if err != nil {
		t.Fatalf("DequantizeFP8Weight from storage: %v", err)
	}
	defer decoded.Close()
	values, err := tensor.Read[float32](decoded)
	if err != nil {
		t.Fatalf("Read decoded: %v", err)
	}
	if values[0] != 1 || values[1] != 448 {
		t.Fatalf("decoded F8_E4M3 = %v, want [1 448]", values)
	}

	raw5, err := parsed.Tensor("w_e5m2")
	if err != nil {
		t.Fatalf("Tensor w_e5m2: %v", err)
	}
	defer raw5.Close()
	decoded5, err := quantization.DequantizeFP8Weight(raw5, 1.0, quantization.FP8E5M2)
	if err != nil {
		t.Fatalf("DequantizeFP8Weight e5m2: %v", err)
	}
	defer decoded5.Close()
	values5, err := tensor.Read[float32](decoded5)
	if err != nil {
		t.Fatalf("Read decoded e5m2: %v", err)
	}
	if values5[0] != 0.5 {
		t.Fatalf("decoded F8_E5M2[0] = %v, want 0.5", values5[0])
	}
}

func TestONNXFP8ElemTypeAdmission(t *testing.T) {
	for code, want := range map[uint64]dtype.DType{17: dtype.Uint8, 19: dtype.Uint8} {
		got, err := onnxElemType(code)
		if err != nil || got != want {
			t.Fatalf("onnxElemType(%d) = %v err=%v, want %v", code, got, err, want)
		}
	}
	for _, code := range []uint64{18, 20} {
		if _, err := onnxElemType(code); err == nil {
			t.Fatalf("onnxElemType(%d) must stay unsupported", code)
		}
	}
}
