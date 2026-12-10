package main

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

// testGGUFBuilder membantu membangun file GGUF minimal untuk tes CLI.
type testGGUFBuilder struct {
	buf       bytes.Buffer
	metadata  []func()
	tensors   []testGGUFTensor
	alignment uint32
}

type testGGUFTensor struct {
	name string
	dims []uint64
	typ  interop.GGMLType
	data []byte
}

func newTestGGUFBuilder() *testGGUFBuilder {
	return &testGGUFBuilder{alignment: 32}
}

func (b *testGGUFBuilder) writeU32(v uint32) { binary.Write(&b.buf, binary.LittleEndian, v) }
func (b *testGGUFBuilder) writeU64(v uint64) { binary.Write(&b.buf, binary.LittleEndian, v) }
func (b *testGGUFBuilder) writeString(s string) {
	b.writeU64(uint64(len(s)))
	b.buf.WriteString(s)
}

func (b *testGGUFBuilder) addMetadata(key string, typ interop.GGUFValueType, val func()) {
	b.metadata = append(b.metadata, func() {
		b.writeString(key)
		b.writeU32(uint32(typ))
		val()
	})
}

func (b *testGGUFBuilder) addTensor(name string, dims []uint64, typ interop.GGMLType, data []byte) {
	b.tensors = append(b.tensors, testGGUFTensor{name: name, dims: dims, typ: typ, data: data})
}

func (b *testGGUFBuilder) build() []byte {
	b.buf.WriteString("GGUF")
	b.writeU32(3)
	b.writeU64(uint64(len(b.tensors)))
	b.writeU64(uint64(len(b.metadata)))

	for _, m := range b.metadata {
		m()
	}

	// Tensor entries.
	cumDataBytes := int64(0)
	for _, t := range b.tensors {
		b.writeString(t.name)
		b.writeU32(uint32(len(t.dims)))
		for _, d := range t.dims {
			b.writeU64(d)
		}
		b.writeU32(uint32(t.typ))
		b.writeU64(uint64(cumDataBytes))
		cumDataBytes += int64(len(t.data))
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

	// Tensor payloads with padding.
	written := int64(0)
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

func buildTestGGUF(t *testing.T) []byte {
	t.Helper()
	b := newTestGGUFBuilder()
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

	embData := make([]byte, 8*4*4)
	for i := range embData {
		embData[i] = 0x33
	}
	b.addTensor("token_embd.weight", []uint64{8, 4}, interop.GGMLTypeF32, embData)

	normData := make([]byte, 4*4)
	for i := range normData {
		normData[i] = 0x11
	}
	b.addTensor("output_norm.weight", []uint64{4}, interop.GGMLTypeF32, normData)

	outData := make([]byte, 8*4*4)
	for i := range outData {
		outData[i] = 0x22
	}
	b.addTensor("output.weight", []uint64{8, 4}, interop.GGMLTypeF32, outData)

	// blk.0.* tensors (1 layer, hidden=4, heads=2, intermediate=16).
	b.addTensor("blk.0.attn_norm.weight", []uint64{4}, interop.GGMLTypeF32, normData)
	qData := make([]byte, 4*4*4)
	for i := range qData {
		qData[i] = 0x44
	}
	b.addTensor("blk.0.attn_q.weight", []uint64{4, 4}, interop.GGMLTypeF32, qData)
	kData := make([]byte, 4*4*4)
	for i := range kData {
		kData[i] = 0x55
	}
	b.addTensor("blk.0.attn_k.weight", []uint64{4, 4}, interop.GGMLTypeF32, kData)
	vData := make([]byte, 4*4*4)
	for i := range vData {
		vData[i] = 0x66
	}
	b.addTensor("blk.0.attn_v.weight", []uint64{4, 4}, interop.GGMLTypeF32, vData)
	oData := make([]byte, 4*4*4)
	for i := range oData {
		oData[i] = 0x77
	}
	b.addTensor("blk.0.attn_output.weight", []uint64{4, 4}, interop.GGMLTypeF32, oData)
	b.addTensor("blk.0.ffn_norm.weight", []uint64{4}, interop.GGMLTypeF32, normData)
	gateData := make([]byte, 16*4*4)
	for i := range gateData {
		gateData[i] = 0x88
	}
	b.addTensor("blk.0.ffn_gate.weight", []uint64{16, 4}, interop.GGMLTypeF32, gateData)
	downData := make([]byte, 4*16*4)
	for i := range downData {
		downData[i] = 0x99
	}
	b.addTensor("blk.0.ffn_down.weight", []uint64{4, 16}, interop.GGMLTypeF32, downData)
	upData := make([]byte, 16*4*4)
	for i := range upData {
		upData[i] = 0xAA
	}
	b.addTensor("blk.0.ffn_up.weight", []uint64{16, 4}, interop.GGMLTypeF32, upData)

	return b.build()
}

func writeTempGGUF(t *testing.T, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write temp GGUF: %v", err)
	}
	return path
}

func TestRunInspect(t *testing.T) {
	data := buildTestGGUF(t)
	path := writeTempGGUF(t, data)

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"inspect", "--path", path}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run inspect: code=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "GGUF version: 3") {
		t.Fatalf("expected GGUF version in output, got: %s", out)
	}
	if !strings.Contains(out, "token_embd.weight") {
		t.Fatalf("expected token_embd.weight in output, got: %s", out)
	}
}

func TestRunValidate(t *testing.T) {
	data := buildTestGGUF(t)
	path := writeTempGGUF(t, data)

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"validate", "--path", path}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run validate: code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "valid") {
		t.Fatalf("expected 'valid' in output, got: %s", stdout.String())
	}
}

func TestRunLoad(t *testing.T) {
	data := buildTestGGUF(t)
	path := writeTempGGUF(t, data)

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"load", "--path", path}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run load: code=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "loaded model: decoder-only") {
		t.Fatalf("expected 'loaded model: decoder-only' in output, got: %s", out)
	}
}

func TestRunGenerate(t *testing.T) {
	data := buildTestGGUF(t)
	path := writeTempGGUF(t, data)

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"generate", "--path", path, "--prompt", "abc"}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run generate: code=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "generated:") {
		t.Fatalf("expected 'generated:' in output, got: %s", out)
	}
}

func TestRunBenchmark(t *testing.T) {
	data := buildTestGGUF(t)
	path := writeTempGGUF(t, data)

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"benchmark", "--path", path, "--runs", "3"}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run benchmark: code=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "benchmark:") {
		t.Fatalf("expected 'benchmark:' in output, got: %s", out)
	}
	for _, want := range []string{"load_time=", "forward_tokens_per_sec=", "heap_total_alloc_delta_bytes=", "tensor_payload_bytes="} {
		if !strings.Contains(out, want) {
			t.Fatalf("benchmark output missing %q: %s", want, out)
		}
	}
}

// Bug hunt: --runs=0 harus ditolak sebagai flag error (exit 2), bukan
// panic integer divide by zero sesudah model berhasil dimuat.
func TestRunBenchmarkZeroRuns(t *testing.T) {
	data := buildTestGGUF(t)
	path := writeTempGGUF(t, data)

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"benchmark", "--path", path, "--runs", "0"}, stdout, stderr)
	if code != 2 {
		t.Fatalf("runs=0: code=%d stderr=%s, want 2", code, stderr.String())
	}
}

func TestRunManifest(t *testing.T) {
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"manifest", "--platform", "linux/amd64"}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run manifest: code=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	for _, want := range []string{`"schema_version": 1`, `"platform": "linux/amd64"`, `"Q4_0"`, `"int8-matmul-integer"`, `"parity_verified": true`} {
		if !strings.Contains(out, want) {
			t.Fatalf("manifest output missing %q", want)
		}
	}
}

func TestRunUnknownCommand(t *testing.T) {
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"frobnicate"}, stdout, stderr)
	if code == 0 {
		t.Fatalf("expected non-zero exit code for unknown command")
	}
}

func TestRunNoArgs(t *testing.T) {
	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{}, stdout, stderr)
	if code == 0 {
		t.Fatalf("expected non-zero exit code for no args")
	}
}

func TestRunCapabilities(t *testing.T) {
	// Bangun model ONNX Add sederhana melalui API publik interop.
	model, err := interop.NewONNXModel(8, 13, "cap-test")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	defer model.Close()
	if err := model.AddInput(interop.ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true}); err != nil {
		t.Fatalf("AddInput: %v", err)
	}
	w, err := tensor.From([]float32{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer w.Close()
	if err := model.SetInitializer("w", w); err != nil {
		t.Fatalf("SetInitializer: %v", err)
	}
	if err := model.AddNode(interop.ONNXNode{
		Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"},
		Attributes: map[string]interop.ONNXAttribute{},
	}); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := model.AddOutput(interop.ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}, ShapeKnown: true}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	data, err := interop.MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	path := filepath.Join(t.TempDir(), "model.onnx")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write model: %v", err)
	}

	stdout := &bytes.Buffer{}
	stderr := &bytes.Buffer{}
	code := run([]string{"capabilities", "--path", path}, stdout, stderr)
	if code != 0 {
		t.Fatalf("run capabilities: code=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	for _, want := range []string{`"Add"`, `"recommended"`, "purego-reference"} {
		if !strings.Contains(out, want) {
			t.Fatalf("capabilities output missing %q: %s", want, out)
		}
	}
}

// writeF32 helper for builder.
func (b *testGGUFBuilder) writeF32(v float32) { binary.Write(&b.buf, binary.LittleEndian, v) }
