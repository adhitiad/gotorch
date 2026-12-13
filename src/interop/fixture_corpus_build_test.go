package interop

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Helper generator T43.1: setiap fungsi menulis byte fixture yang
// deterministik ke bawah src/interop/testdata/corpus lalu memulangkan
// pin path/ukuran/SHA-256. Tidak ada fixture yang diambil dari jaringan.

func fixtureCorpusRepoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatalf("resolve repository root: %v", err)
	}
	return root
}

func fixtureDigest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func writeFixtureBytes(t *testing.T, root, rel string, data []byte) FixtureFile {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("create fixture directory for %s: %v", rel, err)
	}
	if err := os.WriteFile(full, data, 0o644); err != nil {
		t.Fatalf("write fixture %s: %v", rel, err)
	}
	return FixtureFile{Path: rel, SizeBytes: int64(len(data)), SHA256: fixtureDigest(data)}
}

func pinExistingFixture(t *testing.T, root, rel string) FixtureFile {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("read existing fixture %s: %v", rel, err)
	}
	return FixtureFile{Path: rel, SizeBytes: int64(len(data)), SHA256: fixtureDigest(data)}
}

func corpusRel(parts ...string) string {
	base := []string{"src", "interop", "testdata", "corpus"}
	return filepath.ToSlash(filepath.Join(append(base, parts...)...))
}

func buildSafetensorsSingle(t *testing.T, root string) []FixtureFile {
	t.Helper()
	rel := corpusRel("safetensors", "single-f32.safetensors")
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("create safetensors fixture directory: %v", err)
	}
	f32 := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer f32.Close()
	f16 := mustTensor(t, []tensor.Float16Bits{
		tensor.Float32ToFloat16Bits(5),
		tensor.Float32ToFloat16Bits(6),
	}, 2)
	defer f16.Close()
	entries := []SafetensorsWriteEntry{
		{Name: "a.weight", Tensor: f32},
		{Name: "b.weight", Tensor: f16},
	}
	if err := WriteSafetensorsFile(full, entries, map[string]string{"format": "pt"}, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("write safetensors fixture: %v", err)
	}
	return []FixtureFile{pinExistingFixture(t, root, rel)}
}

func buildSafetensorsSharded(t *testing.T, root string) []FixtureFile {
	t.Helper()
	relDir := corpusRel("safetensors", "indexed")
	dir := filepath.Join(root, filepath.FromSlash(relDir))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("create sharded safetensors directory: %v", err)
	}
	writeShardedSafetensorsFixture(t, dir, false)
	return []FixtureFile{
		pinExistingFixture(t, root, filepath.ToSlash(filepath.Join(relDir, SafetensorsIndexFileName))),
		pinExistingFixture(t, root, filepath.ToSlash(filepath.Join(relDir, shardedFile1))),
		pinExistingFixture(t, root, filepath.ToSlash(filepath.Join(relDir, shardedFile2))),
	}
}

func buildSafetensorsTruncated(t *testing.T, root string) []FixtureFile {
	t.Helper()
	valid := buildSafetensorsSingle(t, root)
	full := filepath.Join(root, filepath.FromSlash(valid[0].Path))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("read valid safetensors: %v", err)
	}
	rel := corpusRel("safetensors", "truncated.safetensors")
	return []FixtureFile{writeFixtureBytes(t, root, rel, data[:len(data)-4])}
}

func buildSafetensorsMalformedHeader(t *testing.T, root string) []FixtureFile {
	t.Helper()
	header := []byte("{this is not a safetensors header")
	data := make([]byte, 8)
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	data = append(data, header...)
	data = append(data, []byte{0, 0, 0, 0}...)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("safetensors", "malformed-header.safetensors"), data)}
}

func buildSafetensorsOverlappingOffsets(t *testing.T, root string) []FixtureFile {
	t.Helper()
	header := []byte(`{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`)
	data := make([]byte, 8)
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	data = append(data, header...)
	data = append(data, make([]byte, 8)...)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("safetensors", "overlapping-offsets.safetensors"), data)}
}

func buildGGUFValid(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildGGUF(t, 3, []ggufTestTensor{{
		name: "weight", dims: []uint64{2, 2}, typ: GGMLTypeF32,
		payload: float32Raw(1, 2, 3, 4),
	}}, nil)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("gguf", "tiny-v3.gguf"), data)}
}

func buildGGUFUnsupportedVersion(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildGGUF(t, 99, []ggufTestTensor{{
		name: "weight", dims: []uint64{2}, typ: GGMLTypeF32,
		payload: float32Raw(1, 2),
	}}, nil)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("gguf", "unsupported-version.gguf"), data)}
}

func buildGGUFTruncated(t *testing.T, root string) []FixtureFile {
	t.Helper()
	valid := buildGGUFValid(t, root)
	full := filepath.Join(root, filepath.FromSlash(valid[0].Path))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("read valid gguf: %v", err)
	}
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("gguf", "truncated.gguf"), data[:len(data)-8])}
}

func buildGGUFHugeTensorCount(t *testing.T, root string) []FixtureFile {
	t.Helper()
	valid := buildGGUFValid(t, root)
	full := filepath.Join(root, filepath.FromSlash(valid[0].Path))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("read valid gguf: %v", err)
	}
	binary.LittleEndian.PutUint64(data[8:16], 1<<40)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("gguf", "huge-tensor-count.gguf"), data)}
}

func buildNativeValid(t *testing.T, root string) []FixtureFile {
	t.Helper()
	state := nn.NewStateDict()
	value := mustTensor(t, []float32{1.5, -2, 3}, 3)
	if err := state.Put("weight", value); err != nil {
		t.Fatalf("state.Put: %v", err)
	}
	_ = value.Close()
	defer state.Close()
	data, err := MarshalNativeState(state, map[string]string{"architecture": "toy"}, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("MarshalNativeState: %v", err)
	}
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("native", "tiny-state.native"), data)}
}

func buildNativeDigestMismatch(t *testing.T, root string) []FixtureFile {
	t.Helper()
	valid := buildNativeValid(t, root)
	full := filepath.Join(root, filepath.FromSlash(valid[0].Path))
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatalf("read valid native fixture: %v", err)
	}
	data[len(data)-1] ^= 0xff
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("native", "digest-mismatch.native"), data)}
}

func buildONNXValid(t *testing.T, root string) []FixtureFile {
	t.Helper()
	rel := corpusRel("onnx", "tiny-add.onnx")
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("create onnx fixture directory: %v", err)
	}
	buildONNXConformanceFixture(t, full)
	return []FixtureFile{pinExistingFixture(t, root, rel)}
}

func buildONNXMalformed(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := []byte{0x0a, 0xff, 0xff, 0xff, 0xff, 0x0f}
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("onnx", "malformed.onnx"), data)}
}

func buildONNXExternalData(t *testing.T, root string) []FixtureFile {
	t.Helper()
	initializer := onnxExternalInitializer("w", []int64{2}, 1, [][2]string{{"location", "w.bin"}}, nil)
	data := onnxExternalModelBytes(initializer)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("onnx", "external-data.onnx"), data)}
}
