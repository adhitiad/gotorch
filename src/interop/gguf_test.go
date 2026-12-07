package interop

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

type ggufTestKV struct {
	key   string
	typ   GGUFValueType
	write func(buf *bytes.Buffer)
}

type ggufTestTensor struct {
	name           string
	dims           []uint64
	typ            GGMLType
	payload        []byte
	offsetOverride *uint64
}

func ggufWriteString(buf *bytes.Buffer, value string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(value)))
	buf.WriteString(value)
}

func ggufTestMetadata() []ggufTestKV {
	return []ggufTestKV{
		{key: "general.name", typ: GGUFValueString, write: func(buf *bytes.Buffer) { ggufWriteString(buf, "test-model") }},
		{key: "general.alignment", typ: GGUFValueUint32, write: func(buf *bytes.Buffer) { _ = binary.Write(buf, binary.LittleEndian, uint32(16)) }},
		{key: "test.count", typ: GGUFValueUint64, write: func(buf *bytes.Buffer) { _ = binary.Write(buf, binary.LittleEndian, uint64(42)) }},
		{key: "test.ratio", typ: GGUFValueFloat32, write: func(buf *bytes.Buffer) { _ = binary.Write(buf, binary.LittleEndian, math.Float32bits(1.5)) }},
		{key: "test.tags", typ: GGUFValueArray, write: func(buf *bytes.Buffer) {
			_ = binary.Write(buf, binary.LittleEndian, uint32(GGUFValueString))
			_ = binary.Write(buf, binary.LittleEndian, uint64(2))
			ggufWriteString(buf, "a")
			ggufWriteString(buf, "b")
		}},
	}
}

func ggufAlignTest(value, alignment int) int {
	if value%alignment == 0 {
		return value
	}
	return value + alignment - value%alignment
}

func buildGGUF(t testing.TB, version uint32, tensors []ggufTestTensor, extraMetadata []ggufTestKV) []byte {
	t.Helper()
	metadata := append(ggufTestMetadata(), extraMetadata...)
	headerWith := func(offsets []uint64) []byte {
		var buf bytes.Buffer
		_ = binary.Write(&buf, binary.LittleEndian, uint32(0x46554747))
		_ = binary.Write(&buf, binary.LittleEndian, version)
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(tensors)))
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(metadata)))
		for _, kv := range metadata {
			ggufWriteString(&buf, kv.key)
			_ = binary.Write(&buf, binary.LittleEndian, uint32(kv.typ))
			kv.write(&buf)
		}
		for i, tensor := range tensors {
			ggufWriteString(&buf, tensor.name)
			_ = binary.Write(&buf, binary.LittleEndian, uint32(len(tensor.dims)))
			for _, dim := range tensor.dims {
				_ = binary.Write(&buf, binary.LittleEndian, dim)
			}
			_ = binary.Write(&buf, binary.LittleEndian, uint32(tensor.typ))
			_ = binary.Write(&buf, binary.LittleEndian, offsets[i])
		}
		return buf.Bytes()
	}

	placeholder := make([]uint64, len(tensors))
	headerLen := len(headerWith(placeholder))
	dataStart := ggufAlignTest(headerLen, 16)
	offsets := make([]uint64, len(tensors))
	cursor := 0
	for i, tensor := range tensors {
		if tensor.offsetOverride != nil {
			offsets[i] = *tensor.offsetOverride
			continue
		}
		offsets[i] = uint64(cursor)
		cursor += len(tensor.payload)
		cursor = ggufAlignTest(cursor, 16)
	}
	header := headerWith(offsets)
	out := append([]byte(nil), header...)
	for len(out) < dataStart {
		out = append(out, 0)
	}
	cursor = 0
	for i, tensor := range tensors {
		absolute := dataStart + int(offsets[i])
		for len(out) < absolute {
			out = append(out, 0)
		}
		end := absolute + len(tensor.payload)
		if len(out) < end {
			grown := make([]byte, end)
			copy(grown, out)
			out = grown
		}
		copy(out[absolute:end], tensor.payload)
		cursor = int(offsets[i]) + len(tensor.payload)
		_ = cursor
	}
	return out
}

func ggufF32Payload(values ...float32) []byte {
	var buf bytes.Buffer
	for _, value := range values {
		_ = binary.Write(&buf, binary.LittleEndian, math.Float32bits(value))
	}
	return buf.Bytes()
}

func ggufHalfBits(value uint16) []byte {
	var buf [2]byte
	binary.LittleEndian.PutUint16(buf[:], value)
	return buf[:]
}

func ggufQ8Block(scaleBits uint16, values []int8) []byte {
	block := append([]byte(nil), ggufHalfBits(scaleBits)...)
	for _, value := range values {
		block = append(block, byte(value))
	}
	return block
}

func ggufTestTensors() []ggufTestTensor {
	q8Values := make([]int8, 32)
	for i := range q8Values {
		q8Values[i] = int8(i - 16)
	}
	q4Payload := append([]byte(nil), ggufHalfBits(0x4000)...) // scale 2.0
	q4Payload = append(q4Payload, 0x21)                       // low nibble 1, high nibble 2
	for i := 1; i < 16; i++ {
		q4Payload = append(q4Payload, 0x88) // both nibbles 8 -> (8-8)*2 = 0
	}
	return []ggufTestTensor{
		{name: "a.f32", dims: []uint64{3, 2}, typ: GGMLTypeF32, payload: ggufF32Payload(1, 2, 3, 4, 5, 6)},
		{name: "b.q8", dims: []uint64{32}, typ: GGMLTypeQ8_0, payload: ggufQ8Block(0x3800, q8Values)},
		{name: "c.q4", dims: []uint64{32}, typ: GGMLTypeQ4_0, payload: q4Payload},
	}
}

func TestGGUFParseGoldenFile(t *testing.T) {
	data := buildGGUF(t, 3, ggufTestTensors(), nil)
	file, err := ParseGGUF(sectionReaderForTest(data), DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUF: %v", err)
	}
	if file.Version() != 3 || file.Alignment() != 16 {
		t.Fatalf("header = version %d alignment %d", file.Version(), file.Alignment())
	}
	nameValue, ok := file.Metadata("general.name")
	if !ok || nameValue.String != "test-model" {
		t.Fatalf("general.name = %+v/%v", nameValue, ok)
	}
	countValue, ok := file.Metadata("test.count")
	if !ok || countValue.UInt64 != 42 {
		t.Fatalf("test.count = %+v/%v", countValue, ok)
	}
	tagsValue, ok := file.Metadata("test.tags")
	if !ok || len(tagsValue.Array) != 2 || tagsValue.Array[1].String != "b" {
		t.Fatalf("test.tags = %+v/%v", tagsValue, ok)
	}
	if names := file.TensorNames(); len(names) != 3 || names[0] != "a.f32" || names[2] != "c.q4" {
		t.Fatalf("tensor names = %v", names)
	}
	info, ok := file.Tensor("a.f32")
	if !ok || info.Elements != 6 || len(info.Dimensions) != 2 || info.Dimensions[0] != 3 {
		t.Fatalf("a.f32 info = %+v/%v", info, ok)
	}
	values, err := file.TensorFloat32("a.f32")
	if err != nil {
		t.Fatalf("TensorFloat32(a.f32): %v", err)
	}
	for i, want := range []float32{1, 2, 3, 4, 5, 6} {
		if values[i] != want {
			t.Fatalf("a.f32 value[%d] = %v, want %v", i, values[i], want)
		}
	}
	q8Values, err := file.TensorFloat32("b.q8")
	if err != nil {
		t.Fatalf("TensorFloat32(b.q8): %v", err)
	}
	// scale 0.5, qs[i] = i-16: value[0] = -8, value[16] = 0, value[31] = 7.5.
	if q8Values[0] != -8 || q8Values[16] != 0 || q8Values[31] != 7.5 {
		t.Fatalf("q8 decoded = %v[0]=%v [16]=%v [31]=%v", q8Values[:3], q8Values[0], q8Values[16], q8Values[31])
	}
	q4Values, err := file.TensorFloat32("c.q4")
	if err != nil {
		t.Fatalf("TensorFloat32(c.q4): %v", err)
	}
	if q4Values[0] != -14 || q4Values[16] != -12 || q4Values[1] != 0 {
		t.Fatalf("q4 decoded[0]=%v [16]=%v [1]=%v", q4Values[0], q4Values[16], q4Values[1])
	}
}

func sectionReaderForTest(data []byte) ggufBytesReader { return ggufBytesReader{data: data} }

type ggufBytesReader struct{ data []byte }

func (r ggufBytesReader) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 || off > int64(len(r.data)) {
		return 0, errors.New("offset out of range")
	}
	n := copy(p, r.data[off:])
	if n < len(p) {
		return n, errors.New("unexpected EOF")
	}
	return n, nil
}
func (r ggufBytesReader) Size() int64 { return int64(len(r.data)) }

func TestGGUFParseFileAndClose(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(path, buildGGUF(t, 3, ggufTestTensors(), nil), 0o600); err != nil {
		t.Fatalf("write GGUF: %v", err)
	}
	file, err := ParseGGUFFile(path, DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	if len(file.TensorNames()) != 3 {
		t.Fatalf("tensor names = %v", file.TensorNames())
	}
	if err := file.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := file.Close(); err != nil {
		t.Fatalf("second Close should be idempotent: %v", err)
	}
}

func TestGGUFRejectsCorruptAndUnsupportedFiles(t *testing.T) {
	valid := buildGGUF(t, 3, ggufTestTensors(), nil)

	badMagic := append([]byte(nil), valid...)
	badMagic[0] = 'X'
	if _, err := ParseGGUF(sectionReaderForTest(badMagic), DefaultGGUFLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("bad magic error = %v", err)
	}
	if _, err := ParseGGUF(sectionReaderForTest(buildGGUF(t, 1, ggufTestTensors(), nil)), DefaultGGUFLimits()); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("version 1 error = %v, want ErrUnsupportedSerializationVersion", err)
	}
	if _, err := ParseGGUF(sectionReaderForTest(valid[:len(valid)-1]), DefaultGGUFLimits()); err == nil {
		t.Fatal("truncated GGUF was accepted")
	}

	duplicate := append(ggufTestTensors(), ggufTestTensors()[0])
	if _, err := ParseGGUF(sectionReaderForTest(buildGGUF(t, 3, duplicate, nil)), DefaultGGUFLimits()); err == nil {
		t.Fatal("duplicate GGUF tensor name was accepted")
	}

	misaligned := ggufTestTensors()
	offset := uint64(8)
	misaligned[0].offsetOverride = &offset
	if _, err := ParseGGUF(sectionReaderForTest(buildGGUF(t, 3, misaligned, nil)), DefaultGGUFLimits()); err == nil {
		t.Fatal("misaligned GGUF tensor was accepted")
	}

	overlapping := ggufTestTensors()
	zero := uint64(0)
	overlapping[1].offsetOverride = &zero
	if _, err := ParseGGUF(sectionReaderForTest(buildGGUF(t, 3, overlapping, nil)), DefaultGGUFLimits()); err == nil {
		t.Fatal("overlapping GGUF tensors were accepted")
	}

	unknownType := ggufTestTensors()
	unknownType[0].typ = GGMLType(99)
	if _, err := ParseGGUF(sectionReaderForTest(buildGGUF(t, 3, unknownType, nil)), DefaultGGUFLimits()); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown GGML type error = %v, want ErrUnsupportedOperation", err)
	}

	split := []ggufTestKV{{key: ggufSplitCountKey, typ: GGUFValueUint32, write: func(buf *bytes.Buffer) { _ = binary.Write(buf, binary.LittleEndian, uint32(2)) }}}
	if _, err := ParseGGUF(sectionReaderForTest(buildGGUF(t, 3, ggufTestTensors(), split)), DefaultGGUFLimits()); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("split GGUF error = %v, want ErrUnsupportedOperation", err)
	}

	tinyLimits := DefaultGGUFLimits()
	tinyLimits.MaxTensors = 1
	if _, err := ParseGGUF(sectionReaderForTest(valid), tinyLimits); !IsResourceLimit(err) {
		t.Fatalf("tensor limit error = %v, want resource limit", err)
	}
}

func TestGGMLBlockDecodersGolden(t *testing.T) {
	t.Run("q4_1", func(t *testing.T) {
		block := append([]byte(nil), ggufHalfBits(0x4000)...) // scale 2
		block = append(block, ggufHalfBits(0x3C00)...)        // minimum 1
		block = append(block, 0x21)                           // low 1 -> 3, high 2 -> 5
		for i := 1; i < 16; i++ {
			block = append(block, 0x00)
		}
		values, err := DequantizeGGMLTensor(GGMLTypeQ4_1, block, 32)
		if err != nil {
			t.Fatalf("Dequantize Q4_1: %v", err)
		}
		if values[0] != 3 || values[16] != 5 || values[1] != 1 {
			t.Fatalf("Q4_1 decoded[0]=%v [16]=%v [1]=%v", values[0], values[16], values[1])
		}
	})
	t.Run("q5_0", func(t *testing.T) {
		block := append([]byte(nil), ggufHalfBits(0x3C00)...) // scale 1
		var highBits [4]byte
		binary.LittleEndian.PutUint32(highBits[:], 1) // bit0 set
		block = append(block, highBits[:]...)
		block = append(block, 0x10) // low 0 -> (0|16)-16 = 0; high 1 -> -15
		for i := 1; i < 16; i++ {
			block = append(block, 0x88)
		}
		values, err := DequantizeGGMLTensor(GGMLTypeQ5_0, block, 32)
		if err != nil {
			t.Fatalf("Dequantize Q5_0: %v", err)
		}
		if values[0] != 0 || values[16] != -15 {
			t.Fatalf("Q5_0 decoded[0]=%v [16]=%v", values[0], values[16])
		}
	})
	t.Run("q5_1", func(t *testing.T) {
		block := append([]byte(nil), ggufHalfBits(0x3C00)...) // scale 1
		block = append(block, ggufHalfBits(0x4900)...)        // minimum 10
		var highBits [4]byte
		binary.LittleEndian.PutUint32(highBits[:], 1<<16) // bit16 set (high nibble of byte 0)
		block = append(block, highBits[:]...)
		block = append(block, 0x00)
		for i := 1; i < 16; i++ {
			block = append(block, 0x00)
		}
		values, err := DequantizeGGMLTensor(GGMLTypeQ5_1, block, 32)
		if err != nil {
			t.Fatalf("Dequantize Q5_1: %v", err)
		}
		if values[0] != 10 || values[16] != 26 {
			t.Fatalf("Q5_1 decoded[0]=%v [16]=%v", values[0], values[16])
		}
	})
	t.Run("q8_1", func(t *testing.T) {
		block := append([]byte(nil), ggufHalfBits(0x3800)...) // scale 0.5
		block = append(block, ggufHalfBits(0x3C00)...)        // minimum 1
		block = append(block, byte(4), 254)
		for i := 2; i < 32; i++ {
			block = append(block, 0)
		}
		values, err := DequantizeGGMLTensor(GGMLTypeQ8_1, block, 32)
		if err != nil {
			t.Fatalf("Dequantize Q8_1: %v", err)
		}
		if values[0] != 3 || values[1] != 0 {
			t.Fatalf("Q8_1 decoded[0]=%v [1]=%v", values[0], values[1])
		}
	})
	t.Run("f16", func(t *testing.T) {
		block := append(append([]byte(nil), ggufHalfBits(0x3E00)...), ggufHalfBits(0xC000)...)
		values, err := DequantizeGGMLTensor(GGMLTypeF16, block, 2)
		if err != nil {
			t.Fatalf("Dequantize F16: %v", err)
		}
		if values[0] != 1.5 || values[1] != -2 {
			t.Fatalf("F16 decoded = %v", values)
		}
	})
}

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
