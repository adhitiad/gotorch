package inference

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

func TestGGUFOneTensorParse(t *testing.T) {
	// Build a minimal GGUF file manually with exact control over layout.
	// Use a simple uint32 metadata entry (no string) to isolate any string
	// metadata parsing issues.
	var buf bytes.Buffer
	writeU32 := func(v uint32) { binary.Write(&buf, binary.LittleEndian, v) }
	writeU64 := func(v uint64) { binary.Write(&buf, binary.LittleEndian, v) }
	writeString := func(s string) {
		writeU64(uint64(len(s)))
		buf.WriteString(s)
	}

	// Header.
	buf.WriteString("GGUF")
	writeU32(3) // version
	writeU64(1) // tensor count
	writeU64(1) // metadata count

	// Metadata: llama.vocab_size = 8 (uint32).
	writeString("llama.vocab_size")
	writeU32(4) // type uint32
	writeU32(8) // value 8

	// Tensor entry: token_embd.weight [8, 4] F32, offset 0 (relative to
	// tensor data section start, which equals 0 for the first tensor).
	writeString("token_embd.weight")
	writeU32(2) // dims count
	writeU64(8)
	writeU64(4)
	writeU32(0) // type F32
	writeU64(0) // offset

	// Alignment to 32 before tensor data.
	pos := int64(buf.Len())
	if pos%32 != 0 {
		pad := 32 - pos%32
		for i := int64(0); i < pad; i++ {
			buf.WriteByte(0)
		}
	}

	// Tensor data: 8*4 = 32 elements * 4 bytes = 128 bytes.
	embData := make([]byte, 128)
	for i := range embData {
		embData[i] = 0x33
	}
	buf.Write(embData)

	data := buf.Bytes()
	t.Logf("One-tensor GGUF size: %d bytes", len(data))
	t.Logf("One-tensor GGUF hex: %x", data)

	// Write to temp file and parse via ParseGGUFFile.
	tmpPath := os.TempDir() + "/gguf-test-one-tensor.gguf"
	if err := os.WriteFile(tmpPath, data, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	defer os.Remove(tmpPath)

	file, err := interop.ParseGGUFFile(tmpPath, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()

	t.Logf("version: %d", file.Version())
	t.Logf("alignment: %d", file.Alignment())
	t.Logf("metadata keys: %v", file.MetadataKeys())
	t.Logf("tensor names: %v", file.TensorNames())
	if len(file.TensorNames()) != 1 {
		t.Fatalf("expected 1 tensor, got %d: %v", len(file.TensorNames()), file.TensorNames())
	}
	info, ok := file.Tensor("token_embd.weight")
	if !ok {
		t.Fatal("token_embd.weight not found")
	}
	t.Logf("tensor info: name=%q dims=%v type=%d offset=%d byteSize=%d",
		info.Name, info.Dimensions, info.Type, info.Offset, info.ByteSize)
	values, err := file.TensorFloat32("token_embd.weight")
	if err != nil {
		t.Fatalf("TensorFloat32: %v", err)
	}
	if len(values) != 32 {
		t.Fatalf("expected 32 values, got %d", len(values))
	}
}

func TestGGUFLoadAndForward(t *testing.T) {
	data := buildMinimalGGUF(t)
	t.Logf("GGUF file size: %d bytes", len(data))
	if len(data) > 512 {
		t.Logf("GGUF file hex (first 512): %x", data[:512])
	} else {
		t.Logf("GGUF file hex: %x", data)
	}

	// Parse via io.NewSectionReader wrapping bytes.NewReader.
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()

	// Verify tensor can be read back.
	values, err := file.TensorFloat32("token_embd.weight")
	if err != nil {
		t.Fatalf("TensorFloat32: %v", err)
	}
	if len(values) != 32 {
		t.Fatalf("expected 32 values, got %d", len(values))
	}

	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{
			Name:       info.Name,
			DType:      "F32",
			Dimensions: dims,
			ByteSize:   info.ByteSize,
			QuantType:  "none",
		})
	}

	art := &ModelArtifact{
		Format:      ModelFormatGGUF,
		Path:        "test.gguf",
		TensorInfos: tensorInfos,
	}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close(context.Background())

	if model.Descriptor().ID != "decoder-only" {
		t.Fatalf("descriptor id: %q", model.Descriptor().ID)
	}
	if model.Manifest().Architecture != "decoder-only" {
		t.Fatalf("manifest architecture: %q", model.Manifest().Architecture)
	}

	out, _, err := model.Forward(context.Background(), []int64{0, 1, 2}, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if out == nil {
		t.Fatal("Forward returned nil output")
	}
}

func TestGGUFLoadRejectsMissingTensor(t *testing.T) {
	data := buildMinimalGGUF(t)
	tmpFile, err := os.CreateTemp("", "gguf-test-*.gguf")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	defer os.Remove(tmpFile.Name())
	if _, err := tmpFile.Write(data); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if err := tmpFile.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	file, err := interop.ParseGGUFFile(tmpFile.Name(), interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()

	// Artifact missing most tensors.
	art := &ModelArtifact{
		Format: ModelFormatGGUF,
		Path:   "test.gguf",
		TensorInfos: []TensorInfo{
			{Name: "token_embd.weight", DType: "F32", Dimensions: []int64{8, 4}, ByteSize: 128, QuantType: "none"},
		},
	}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	_, err = loader.Load(context.Background())
	if !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("Load missing tensors: got %v, want ErrMissingWeights", err)
	}
}

func TestGGUFClose(t *testing.T) {
	data := buildMinimalGGUF(t)
	tmpFile, err := os.CreateTemp("", "gguf-test-*.gguf")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	defer os.Remove(tmpFile.Name())
	if _, err := tmpFile.Write(data); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if err := tmpFile.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	file, err := interop.ParseGGUFFile(tmpFile.Name(), interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}

	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{
			Name:       info.Name,
			DType:      "F32",
			Dimensions: dims,
			ByteSize:   info.ByteSize,
			QuantType:  "none",
		})
	}

	art := &ModelArtifact{
		Format:      ModelFormatGGUF,
		Path:        "test.gguf",
		TensorInfos: tensorInfos,
	}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Idempotent close.
	if err := model.Close(context.Background()); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}
