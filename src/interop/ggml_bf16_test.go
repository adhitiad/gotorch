package interop

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Golden BF16 TASK_39 T39.1: setiap bit pattern BF16 harus terdekode
// menjadi float32 dengan bit persis (bits << 16), termasuk nol
// bertanda, Inf, payload NaN, dan subnormal terkecil. BF16 adalah tipe
// GGML distinct (enum upstream 30), bukan alias F16.
func TestGGMLBF16GoldenDecode(t *testing.T) {
	cases := []struct {
		name string
		bits uint16
	}{
		{"one", 0x3F80},
		{"negative-two", 0xC000},
		{"positive-zero", 0x0000},
		{"negative-zero", 0x8000},
		{"positive-inf", 0x7F80},
		{"negative-inf", 0xFF80},
		{"nan-payload", 0x7FC1},
		{"negative-nan", 0xFFC2},
		{"smallest-subnormal", 0x0001},
		{"negative-subnormal", 0x8001},
		{"largest-finite", 0x7F7F},
		{"smallest-normal", 0x0080},
	}
	payload := make([]byte, 2*len(cases))
	for i, tc := range cases {
		binary.LittleEndian.PutUint16(payload[i*2:], tc.bits)
	}
	values, err := DequantizeGGMLTensor(GGMLTypeBF16, payload, int64(len(cases)))
	if err != nil {
		t.Fatalf("DequantizeGGMLTensor(BF16): %v", err)
	}
	for i, tc := range cases {
		wantBits := uint32(tc.bits) << 16
		gotBits := math.Float32bits(values[i])
		if gotBits != wantBits {
			t.Fatalf("%s: decoded bits %#08x, want %#08x (bf16 %#04x << 16)", tc.name, gotBits, wantBits, tc.bits)
		}
	}
	if !math.IsNaN(float64(values[6])) || !math.Signbit(float64(values[5])) || math.Signbit(float64(values[4])) {
		t.Fatalf("special classification wrong: nan=%v -inf signbit=%v +inf signbit=%v", values[6], math.Signbit(float64(values[7])), math.Signbit(float64(values[4])))
	}
	// Dot product memakai decoder blok yang sama.
	dot, err := DotGGMLTensorFloat32([]float32{2}, GGMLTypeBF16, payload[:2])
	if err != nil {
		t.Fatalf("DotGGMLTensorFloat32(BF16): %v", err)
	}
	if dot != 2 {
		t.Fatalf("dot = %v, want 2", dot)
	}
}

func TestGGMLBF16RegistryLayout(t *testing.T) {
	if GGMLTypeBF16 != 30 {
		t.Fatalf("GGMLTypeBF16 = %d, want pinned upstream enum 30", GGMLTypeBF16)
	}
	if GGMLTypeBF16.String() != "BF16" {
		t.Fatalf("String() = %q, want BF16", GGMLTypeBF16)
	}
	elems, bytes, ok := GGMLTypeBF16.BlockLayout()
	if !ok || elems != 1 || bytes != 2 {
		t.Fatalf("BlockLayout = %d/%d/%v, want 1/2/true", elems, bytes, ok)
	}
	size, err := GGMLTensorBytes(GGMLTypeBF16, 7)
	if err != nil || size != 14 {
		t.Fatalf("GGMLTensorBytes(BF16,7) = %d/%v, want 14", size, err)
	}
	found := false
	for _, typ := range GGMLTypes() {
		if typ == GGMLTypeBF16 {
			found = true
		}
	}
	if !found {
		t.Fatal("GGMLTypes() must contain BF16 as a decodable type")
	}
	// Pemisahan dari F16: bit pattern yang sama ditafsirkan berbeda:
	// F16 0x3F80 = 1.0 juga secara kebetulan, tetapi 0x0001 sebagai F16
	// adalah subnormal 2^-24, sedangkan sebagai BF16 adalah 2^-133.
	f16, err := DequantizeGGMLTensor(GGMLTypeF16, []byte{0x01, 0x00}, 1)
	if err != nil {
		t.Fatal(err)
	}
	bf16, err := DequantizeGGMLTensor(GGMLTypeBF16, []byte{0x01, 0x00}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if math.Float32bits(f16[0]) == math.Float32bits(bf16[0]) {
		t.Fatalf("BF16 and F16 decode must differ for bits 0x0001: f16=%#08x bf16=%#08x", math.Float32bits(f16[0]), math.Float32bits(bf16[0]))
	}
	if _, err := DequantizeGGMLTensor(GGMLTypeBF16, []byte{0x00}, 1); err == nil {
		t.Fatal("truncated BF16 payload must fail")
	}
}

// TestGGUFBF16FileAndAdapter membuktikan berkas GGUF berisi tensor
// BF16 kini ter-parse (sebelumnya tipe tak terdaftar menolak seluruh
// berkas), manifest kanoniknya menyatakan dtype bfloat16 mentah tanpa
// kuantisasi, dan bacaan adapter mengembalikan float32 f32 eksak.
func TestGGUFBF16FileAndAdapter(t *testing.T) {
	bits := []uint16{0x3F80, 0xC000, 0x4000, 0x0000}
	payload := make([]byte, 2*len(bits))
	for i, b := range bits {
		binary.LittleEndian.PutUint16(payload[i*2:], b)
	}
	data := buildGGUF(t, 3, []ggufTestTensor{
		{name: "w.bf16", dims: []uint64{2, 2}, typ: GGMLTypeBF16, payload: payload},
	}, nil)
	dir := t.TempDir()
	path := filepath.Join(dir, "bf16.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := ParseGGUFFile(path, DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile with BF16 tensor: %v", err)
	}
	defer file.Close()
	values, err := file.TensorFloat32("w.bf16")
	if err != nil {
		t.Fatalf("TensorFloat32 BF16: %v", err)
	}
	want := []float32{1, -2, 2, 0}
	for i := range want {
		if values[i] != want[i] {
			t.Fatalf("values[%d] = %v, want %v", i, values[i], want[i])
		}
	}

	adapter, err := NewDefaultGGUFArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	insp, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatalf("GGUF adapter Inspect BF16: %v", err)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 1 {
		t.Fatalf("inspection tensor manifest = %+v", insp.TensorManifest)
	}
	canonical := insp.TensorManifest.Tensors[0]
	if canonical.DType != "bfloat16" || canonical.StorageEncoding != "raw" || canonical.Quantization != nil {
		t.Fatalf("canonical BF16 tensor = %+v, want dtype bfloat16 raw tanpa kuantisasi", canonical)
	}
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: path})
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	storageHandle := handle.(StorageArtifactHandle)
	got, err := storageHandle.ReadTensor(context.Background(), "w.bf16")
	if err != nil {
		t.Fatal(err)
	}
	defer got.Close()
	meta, err := got.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType() != dtype.Float32 {
		t.Fatalf("adapter BF16 read dtype = %s, want float32 dequantized reference", meta.DType())
	}
	flat, err := tensor.Read[float32](got)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if flat[i] != want[i] {
			t.Fatalf("adapter values[%d] = %v, want %v", i, flat[i], want[i])
		}
	}
}
