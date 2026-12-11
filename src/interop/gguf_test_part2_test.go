package interop

import (
	"errors"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestGGMLDotMatchesDequantizedReference(t *testing.T) {
	qs := make([]int8, 32)
	for i := range qs {
		qs[i] = 2
	}
	packed := ggufQ8Block(0x3400, qs) // scale 0.25 -> every value 0.5
	input := make([]float32, 32)
	for i := range input {
		input[i] = 1
	}
	dot, err := DotGGMLTensorFloat32(input, GGMLTypeQ8_0, packed)
	if err != nil {
		t.Fatalf("DotGGMLTensorFloat32: %v", err)
	}
	if dot != 16 {
		t.Fatalf("dot = %v, want 16", dot)
	}
	if _, err := DequantizeGGMLTensor(GGMLTypeQ8_0, packed[:len(packed)-1], 32); err == nil {
		t.Fatal("short Q8_0 payload was accepted")
	}
	if _, err := DequantizeGGMLTensor(GGMLType(42), packed, 32); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown GGML type error = %v, want ErrUnsupportedOperation", err)
	}
}

func FuzzGGUFParse(f *testing.F) {
	valid := buildGGUF(f, 3, ggufTestTensors(), nil)
	f.Add(valid)
	f.Add(valid[:len(valid)/2])
	f.Add([]byte("GGUF"))
	f.Fuzz(func(t *testing.T, data []byte) {
		parsed, err := ParseGGUF(sectionReaderForTest(data), DefaultGGUFLimits())
		if err != nil {
			return
		}
		defer parsed.Close()
		for _, name := range parsed.TensorNames() {
			_, _ = parsed.TensorFloat32(name)
		}
	})
}

// TestGGUFRealFileSmoke mengurai file GGUF nyata hanya bila
// GOTORCH_GGUF_SMOKE_PATH menunjuk ke sana. Tes ini dilewati di CI standar
// dan tidak pernah menjadi dependensi suite.
func TestGGUFRealFileSmoke(t *testing.T) {
	path := os.Getenv("GOTORCH_GGUF_SMOKE_PATH")
	if path == "" {
		t.Skip("GOTORCH_GGUF_SMOKE_PATH is not set")
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat smoke GGUF: %v", err)
	}
	limits := DefaultGGUFLimits()
	limits.MaxFileBytes = info.Size()
	limits.MaxTensorElements = 1 << 31
	file, err := ParseGGUFFile(path, limits)
	if err != nil {
		t.Fatalf("ParseGGUFFile(%q): %v", path, err)
	}
	defer file.Close()

	arch := ""
	if value, ok := file.Metadata("general.architecture"); ok {
		arch = value.String
	}
	names := file.TensorNames()
	histogram := make(map[GGMLType]int)
	for _, name := range names {
		tensorInfo, _ := file.Tensor(name)
		histogram[tensorInfo.Type]++
	}
	decoded := 0
	for _, name := range names {
		tensorInfo, _ := file.Tensor(name)
		if tensorInfo.Elements > 1<<26 {
			continue
		}
		if values, err := file.TensorFloat32(name); err == nil {
			decoded++
			if decoded == 1 {
				t.Logf("first decodable tensor %q type=%s elements=%d first=%v", name, tensorInfo.Type, len(values), values[0])
			}
		}
	}
	t.Logf("GGUF version=%d alignment=%d architecture=%q tensors=%d types=%v decodableDecoded=%d",
		file.Version(), file.Alignment(), arch, len(names), histogram, decoded)
}

func BenchmarkDequantizeGGMLQ8_0(b *testing.B) {
	qs := make([]int8, 32)
	for i := range qs {
		qs[i] = int8(i)
	}
	packed := ggufQ8Block(0x3800, qs)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		values, err := DequantizeGGMLTensor(GGMLTypeQ8_0, packed, 32)
		if err != nil {
			b.Fatal(err)
		}
		_ = values[0]
	}
}

func BenchmarkDotGGMLQ4_0(b *testing.B) {
	packed := append([]byte(nil), ggufHalfBits(0x3C00)...)
	for i := 0; i < 16; i++ {
		packed = append(packed, 0x88)
	}
	input := make([]float32, 32)
	for i := range input {
		input[i] = 1
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		dot, err := DotGGMLTensorFloat32(input, GGMLTypeQ4_0, packed)
		if err != nil {
			b.Fatal(err)
		}
		_ = dot
	}
}
