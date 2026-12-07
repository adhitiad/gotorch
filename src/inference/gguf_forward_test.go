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

// ggufReaderAt adalah pembungkus bytes.Reader yang mengimplementasikan
// GGUFSource (io.ReaderAt + Size).
type ggufReaderAt struct {
	*bytes.Reader
}

func (r ggufReaderAt) Size() int64 { return int64(r.Len()) }

// ggufBuilder membantu membangun file GGUF dalam memori untuk pengujian.
type ggufBuilder struct {
	buf       bytes.Buffer
	metadata  []func()
	tensors   []ggufTensor
	alignment uint32
}

type ggufTensor struct {
	name string
	dims []uint64
	typ  interop.GGMLType
	data []byte // payload bytes (already aligned/padded by caller)
}

func newGGUFBuilder() *ggufBuilder {
	return &ggufBuilder{alignment: 32}
}

func (b *ggufBuilder) writeU32(v uint32)  { binary.Write(&b.buf, binary.LittleEndian, v) }
func (b *ggufBuilder) writeU64(v uint64)  { binary.Write(&b.buf, binary.LittleEndian, v) }
func (b *ggufBuilder) writeF32(v float32) { binary.Write(&b.buf, binary.LittleEndian, v) }
func (b *ggufBuilder) writeString(s string) {
	b.writeU64(uint64(len(s)))
	b.buf.WriteString(s)
}

func (b *ggufBuilder) addMetadata(key string, typ interop.GGUFValueType, val func()) {
	b.metadata = append(b.metadata, func() {
		b.writeString(key)
		b.writeU32(uint32(typ))
		val()
	})
}

func (b *ggufBuilder) addTensor(name string, dims []uint64, typ interop.GGMLType, data []byte) {
	b.tensors = append(b.tensors, ggufTensor{name: name, dims: dims, typ: typ, data: data})
}

func (b *ggufBuilder) build() []byte {
	// Header.
	b.buf.WriteString("GGUF")
	b.writeU32(3) // version
	b.writeU64(uint64(len(b.tensors)))
	b.writeU64(uint64(len(b.metadata)))

	// Metadata.
	for _, m := range b.metadata {
		m()
	}

	// Tensor entries follow metadata immediately (no alignment padding between
	// metadata and tensor entries in the GGUF format). Alignment padding is
	// only applied before the tensor data section.
	// Tensor entries follow metadata immediately. Offsets in tensor entries
	// are relative to the start of the tensor data section (after alignment
	// before tensor payloads). Each tensor payload is alignment-padded so
	// that every tensor starts at an aligned offset, as required by the
	// GGUF format and validated by the parser.
	var cumDataBytes int64
	for _, t := range b.tensors {
		b.writeString(t.name)
		b.writeU32(uint32(len(t.dims)))
		for _, d := range t.dims {
			b.writeU64(d)
		}
		b.writeU32(uint32(t.typ))
		b.writeU64(uint64(cumDataBytes))
		cumDataBytes += int64(len(t.data))
		// Pad this tensor's payload to alignment so the next tensor starts
		// at an aligned offset.
		if rem := cumDataBytes % int64(b.alignment); rem != 0 {
			pad := int64(b.alignment) - rem
			for i := int64(0); i < pad; i++ {
				cumDataBytes++
			}
		}
	}

	// Alignment to tensor data.
	pos := int64(b.buf.Len())
	if pos%int64(b.alignment) != 0 {
		pad := int64(b.alignment) - pos%int64(b.alignment)
		for i := int64(0); i < pad; i++ {
			b.buf.WriteByte(0)
		}
	}

	// Tensor payloads, each alignment-padded.
	var written int64
	for _, t := range b.tensors {
		b.buf.Write(t.data)
		written += int64(len(t.data))
		if rem := written % int64(b.alignment); rem != 0 {
			pad := int64(b.alignment) - rem
			for i := int64(0); i < pad; i++ {
				b.buf.WriteByte(0)
			}
			written += pad
		}
	}

	return b.buf.Bytes()
}

// buildMinimalGGUF creates an in-memory GGUF file with one decoder-only layer,
// all F32 tensors, for testing Forward end-to-end.
// Model: vocab=8, hidden=4, layers=1, heads=2, ctx=8.
func buildMinimalGGUF(t *testing.T) []byte {
	t.Helper()
	b := newGGUFBuilder()

	b.addMetadata("general.architecture", interop.GGUFValueString, func() {
		b.writeString("llama")
	})
	b.addMetadata("llama.vocab_size", interop.GGUFValueUint32, func() {
		b.writeU32(8)
	})
	b.addMetadata("llama.embedding_length", interop.GGUFValueUint32, func() {
		b.writeU32(4)
	})
	b.addMetadata("llama.block_count", interop.GGUFValueUint32, func() {
		b.writeU32(1)
	})
	b.addMetadata("llama.attention.head_count", interop.GGUFValueUint32, func() {
		b.writeU32(2)
	})
	b.addMetadata("llama.attention.head_count_kv", interop.GGUFValueUint32, func() {
		b.writeU32(2)
	})
	b.addMetadata("llama.context_length", interop.GGUFValueUint32, func() {
		b.writeU32(8)
	})
	b.addMetadata("llama.rope.theta", interop.GGUFValueFloat32, func() {
		b.writeF32(10000)
	})
	b.addMetadata("general.alignment", interop.GGUFValueUint32, func() {
		b.writeU32(32)
	})
	b.addMetadata("tokenizer.ggml.model", interop.GGUFValueString, func() {
		b.writeString("llama")
	})

	// token_embd.weight [8, 4] F32 = 32 elements = 128 bytes.
	embData := make([]byte, 8*4*4)
	for i := range embData {
		embData[i] = 0x33 // arbitrary nonzero pattern
	}
	b.addTensor("token_embd.weight", []uint64{8, 4}, interop.GGMLTypeF32, embData)

	// output_norm.weight [4] F32 = 4 elements = 16 bytes.
	normData := make([]byte, 4*4)
	for i := range normData {
		normData[i] = 0x11
	}
	b.addTensor("output_norm.weight", []uint64{4}, interop.GGMLTypeF32, normData)

	// output.weight [8, 4] F32 = 32 elements = 128 bytes.
	outData := make([]byte, 8*4*4)
	for i := range outData {
		outData[i] = 0x22
	}
	b.addTensor("output.weight", []uint64{8, 4}, interop.GGMLTypeF32, outData)

	// blk.0.attn_norm.weight [4] F32.
	b.addTensor("blk.0.attn_norm.weight", []uint64{4}, interop.GGMLTypeF32, normData)
	// blk.0.attn_q.weight [4, 4] F32.
	qData := make([]byte, 4*4*4)
	for i := range qData {
		qData[i] = 0x44
	}
	b.addTensor("blk.0.attn_q.weight", []uint64{4, 4}, interop.GGMLTypeF32, qData)
	// blk.0.attn_k.weight [4, 4] F32.
	kData := make([]byte, 4*4*4)
	for i := range kData {
		kData[i] = 0x55
	}
	b.addTensor("blk.0.attn_k.weight", []uint64{4, 4}, interop.GGMLTypeF32, kData)
	// blk.0.attn_v.weight [4, 4] F32.
	vData := make([]byte, 4*4*4)
	for i := range vData {
		vData[i] = 0x66
	}
	b.addTensor("blk.0.attn_v.weight", []uint64{4, 4}, interop.GGMLTypeF32, vData)
	// blk.0.attn_output.weight [4, 4] F32.
	oData := make([]byte, 4*4*4)
	for i := range oData {
		oData[i] = 0x77
	}
	b.addTensor("blk.0.attn_output.weight", []uint64{4, 4}, interop.GGMLTypeF32, oData)
	// blk.0.ffn_norm.weight [4] F32.
	b.addTensor("blk.0.ffn_norm.weight", []uint64{4}, interop.GGMLTypeF32, normData)
	// blk.0.ffn_gate.weight [16, 4] F32 (intermediate=4*hidden=16).
	gateData := make([]byte, 16*4*4)
	for i := range gateData {
		gateData[i] = 0x88
	}
	b.addTensor("blk.0.ffn_gate.weight", []uint64{16, 4}, interop.GGMLTypeF32, gateData)
	// blk.0.ffn_down.weight [4, 16] F32.
	downData := make([]byte, 4*16*4)
	for i := range downData {
		downData[i] = 0x99
	}
	b.addTensor("blk.0.ffn_down.weight", []uint64{4, 16}, interop.GGMLTypeF32, downData)
	// blk.0.ffn_up.weight [16, 4] F32.
	upData := make([]byte, 16*4*4)
	for i := range upData {
		upData[i] = 0xAA
	}
	b.addTensor("blk.0.ffn_up.weight", []uint64{16, 4}, interop.GGMLTypeF32, upData)

	return b.build()
}

func TestGGUFNameToLogical(t *testing.T) {
	cases := []struct {
		name string
		want string
		ok   bool
	}{
		{"token_embd.weight", "embedding.weight", true},
		{"output_norm.weight", "final_norm.weight", true},
		{"output.weight", "lm_head.weight", true},
		{"blk.0.attn_norm.weight", "layers.0.norm1.weight", true},
		{"blk.0.attn_q.weight", "layers.0.attention.query.weight", true},
		{"blk.0.attn_k.weight", "layers.0.attention.key.weight", true},
		{"blk.0.attn_v.weight", "layers.0.attention.value.weight", true},
		{"blk.0.attn_output.weight", "layers.0.attention.output.weight", true},
		{"blk.0.ffn_norm.weight", "layers.0.norm2.weight", true},
		{"blk.0.ffn_gate.weight", "layers.0.feed_forward.gate.weight", true},
		{"blk.0.ffn_down.weight", "layers.0.feed_forward.down.weight", true},
		{"blk.0.ffn_up.weight", "layers.0.feed_forward.up.weight", true},
		{"blk.3.attn_q.weight", "layers.3.attention.query.weight", true},
		{"unknown.weight", "", false},
		{"blk.weight", "", false},
		{"blk.0.weight", "", false},
	}
	for _, tc := range cases {
		got, ok := ggufNameToLogical(tc.name)
		if ok != tc.ok {
			t.Fatalf("ggufNameToLogical(%q): ok=%v want %v", tc.name, ok, tc.ok)
		}
		if ok && got != tc.want {
			t.Fatalf("ggufNameToLogical(%q): got %q want %q", tc.name, got, tc.want)
		}
	}
}

func TestGGUFComponentToLogical(t *testing.T) {
	if _, ok := ggufComponentToLogical("attn_norm.weight"); !ok {
		t.Fatal("attn_norm.weight should map")
	}
	if _, ok := ggufComponentToLogical("ffn_up.weight"); !ok {
		t.Fatal("ffn_up.weight should map")
	}
	if _, ok := ggufComponentToLogical("unknown.weight"); ok {
		t.Fatal("unknown.weight should not map")
	}
}

func TestGGUFMinimalParse(t *testing.T) {
	// Minimal GGUF: 1 metadata (architecture), 0 tensors.
	b := newGGUFBuilder()
	b.addMetadata("general.architecture", interop.GGUFValueString, func() {
		b.writeString("llama")
	})
	data := b.build()
	t.Logf("Minimal GGUF size: %d bytes", len(data))
	t.Logf("Minimal GGUF hex: %x", data)
	reader := ggufReaderAt{Reader: bytes.NewReader(data)}
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF minimal: %v", err)
	}
	if file.Version() != 3 {
		t.Fatalf("version: %d", file.Version())
	}
	if len(file.TensorNames()) != 0 {
		t.Fatalf("expected 0 tensors, got %d", len(file.TensorNames()))
	}
	_ = file
}

func TestGGUFNoMetaOneTensor(t *testing.T) {
	// Build a GGUF file with 0 metadata and 1 tensor, to isolate whether
	// the issue is in metadata parsing or tensor parsing.
	var buf bytes.Buffer
	writeU32 := func(v uint32) { binary.Write(&buf, binary.LittleEndian, v) }
	writeU64 := func(v uint64) { binary.Write(&buf, binary.LittleEndian, v) }
	writeString := func(s string) {
		writeU64(uint64(len(s)))
		buf.WriteString(s)
	}

	// Header: 0 metadata, 1 tensor.
	buf.WriteString("GGUF")
	writeU32(3)
	writeU64(1) // tensor count
	writeU64(0) // metadata count

	// No metadata, so no alignment needed. dataStart = 24 (end of header).
	// Tensor entry at position 24.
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

	// Tensor data.
	embData := make([]byte, 128)
	for i := range embData {
		embData[i] = 0x33
	}
	buf.Write(embData)

	data := buf.Bytes()
	t.Logf("No-meta GGUF size: %d bytes", len(data))
	t.Logf("No-meta GGUF hex: %x", data)

	tmpPath := os.TempDir() + "/gguf-test-no-meta.gguf"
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
	t.Logf("tensor names: %v", file.TensorNames())
	if len(file.TensorNames()) != 1 {
		t.Fatalf("expected 1 tensor, got %d: %v", len(file.TensorNames()), file.TensorNames())
	}
}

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
