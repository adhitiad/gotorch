package interop

import (
	"archive/zip"
	"encoding/binary"
	"encoding/json"
	"math"
	"testing"
)

// Helper generator T43.1 untuk fixture array dan raw manifest.
func buildNPYValidV1(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npy", "tiny-f32-v1.npy"), data)}
}

func buildNPYValidV2(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPYBytes("<f8", false, []int64{2}, fixtureF64Payload(1.5, -2), 2)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npy", "tiny-f64-v2.npy"), data)}
}

func buildNPYFortran(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPYBytes("<f4", true, []int64{2, 2}, npyF32LEPayload(1, 2, 3, 4), 1)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npy", "fortran-f32.npy"), data)}
}

func buildNPYObjectDType(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPYBytes("|O", false, []int64{1}, []byte{0}, 1)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npy", "object-dtype.npy"), data)}
}

func buildNPYShapeOverflow(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPYBytes("<f4", false, []int64{1 << 62, 8}, nil, 1)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npy", "shape-overflow.npy"), data)}
}

func fixtureF64Payload(values ...float64) []byte {
	out := make([]byte, 8*len(values))
	for i, value := range values {
		binary.LittleEndian.PutUint64(out[i*8:], math.Float64bits(value))
	}
	return out
}

func buildNPZValid(t *testing.T, root string) []FixtureFile {
	t.Helper()
	a := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	b := buildNPYBytes("<i4", false, []int64{1}, []byte{42, 0, 0, 0}, 1)
	data := buildNPZFixture(t, []npzZipEntry{
		{name: "b.weight.npy", method: zip.Deflate, data: b},
		{name: "a.weight.npy", method: zip.Store, data: a},
	})
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npz", "tiny-two-arrays.npz"), data)}
}

func buildNPZLyingUncompressedSize(t *testing.T, root string) []FixtureFile {
	t.Helper()
	payload := buildNPYBytes("<f4", false, []int64{2}, npyF32LEPayload(1, 2), 1)
	data := buildLyingNPZArchive(t, "a.npy", payload, 1<<30)
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npz", "lying-uncompressed-size.npz"), data)}
}

func buildNPZPathTraversal(t *testing.T, root string) []FixtureFile {
	t.Helper()
	payload := buildNPYBytes("<f4", false, []int64{1}, npyF32LEPayload(1), 1)
	data := buildNPZFixture(t, []npzZipEntry{{name: "../escape.npy", method: zip.Store, data: payload}})
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npz", "path-traversal-entry.npz"), data)}
}

func buildNPZNonNPYEntry(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPZFixture(t, []npzZipEntry{{name: "readme.txt", method: zip.Store, data: []byte("not a tensor")}})
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("npz", "non-npy-entry.npz"), data)}
}

func buildAmbiguousZip(t *testing.T, root string) []FixtureFile {
	t.Helper()
	data := buildNPZFixture(t, []npzZipEntry{{name: "weights.bin", method: zip.Store, data: []byte{1, 2, 3, 4}}})
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("ambiguous", "opaque-container.zip"), data)}
}

func buildRawTiny(t *testing.T, root string) []FixtureFile {
	t.Helper()
	aPayload := float32Raw(1, 2)
	bPayload := float32Raw(3, 4, 5)
	manifest := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files: []RawTensorManifestFile{
			{Name: "a.bin", SizeBytes: int64(len(aPayload)), SHA256: fixtureDigest(aPayload)},
			{Name: "b.bin", SizeBytes: int64(len(bPayload)), SHA256: fixtureDigest(bPayload)},
		},
		Tensors: []RawTensorManifestTensor{
			{Name: "a.weight", File: "a.bin", DType: "float32", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "little", ByteOffset: 0, ByteSize: 8, SHA256: fixtureDigest(aPayload)},
			{Name: "b.weight", File: "b.bin", DType: "float32", Shape: []int64{3}, Layout: "contiguous", ByteOrder: "little", ByteOffset: 0, ByteSize: 12, SHA256: fixtureDigest(bPayload)},
		},
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal raw manifest: %v", err)
	}
	return []FixtureFile{
		writeFixtureBytes(t, root, corpusRel("raw", "tiny", "a.bin"), aPayload),
		writeFixtureBytes(t, root, corpusRel("raw", "tiny", "b.bin"), bPayload),
		writeFixtureBytes(t, root, corpusRel("raw", "tiny", "manifest.json"), append(data, '\n')),
	}
}

func buildRawBadDigest(t *testing.T, root string) []FixtureFile {
	t.Helper()
	payload := float32Raw(1, 2)
	manifest := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files: []RawTensorManifestFile{
			{Name: "a.bin", SizeBytes: int64(len(payload)), SHA256: fixtureDigest(payload)},
		},
		Tensors: []RawTensorManifestTensor{
			{Name: "a.weight", File: "a.bin", DType: "float32", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "little", ByteSize: 8, SHA256: fixtureDigest(payload)},
		},
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal raw manifest: %v", err)
	}
	corrupt := append([]byte(nil), payload...)
	corrupt[0] ^= 0xff
	return []FixtureFile{
		writeFixtureBytes(t, root, corpusRel("raw", "bad-digest", "a.bin"), corrupt),
		writeFixtureBytes(t, root, corpusRel("raw", "bad-digest", "manifest.json"), append(data, '\n')),
	}
}

func buildRawPathTraversal(t *testing.T, root string) []FixtureFile {
	t.Helper()
	payload := float32Raw(1, 2)
	manifest := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files: []RawTensorManifestFile{
			{Name: "../escape.bin", SizeBytes: int64(len(payload)), SHA256: fixtureDigest(payload)},
		},
		Tensors: []RawTensorManifestTensor{
			{Name: "a.weight", File: "../escape.bin", DType: "float32", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "little", ByteSize: 8, SHA256: fixtureDigest(payload)},
		},
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal raw manifest: %v", err)
	}
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("raw", "path-traversal", "manifest.json"), append(data, '\n'))}
}

func buildRawOversizedTensor(t *testing.T, root string) []FixtureFile {
	t.Helper()
	manifest := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files: []RawTensorManifestFile{
			{Name: "a.bin", SizeBytes: 8, SHA256: fixtureDigest(make([]byte, 8))},
		},
		Tensors: []RawTensorManifestTensor{
			{Name: "a.weight", File: "a.bin", DType: "float32", Shape: []int64{1 << 40}, Layout: "contiguous", ByteOrder: "little", ByteSize: 1 << 42, SHA256: fixtureDigest(make([]byte, 8))},
		},
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal raw manifest: %v", err)
	}
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("raw", "oversized-declaration", "manifest.json"), append(data, '\n'))}
}

func buildRawUnsupportedSchema(t *testing.T, root string) []FixtureFile {
	t.Helper()
	manifest := map[string]any{
		"schema_version": 2,
		"format":         RawTensorManifestFormat,
		"files":          []map[string]any{{"name": "a.bin", "size_bytes": 8, "sha256": fixtureDigest(make([]byte, 8))}},
		"tensors": []map[string]any{{
			"name": "a.weight", "file": "a.bin", "dtype": "float32", "shape": []int64{2},
			"layout": "contiguous", "byte_order": "little", "byte_offset": 0, "byte_size": 8,
			"sha256": fixtureDigest(make([]byte, 8)),
		}},
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		t.Fatalf("marshal raw manifest: %v", err)
	}
	return []FixtureFile{writeFixtureBytes(t, root, corpusRel("raw", "unsupported-schema", "manifest.json"), append(data, '\n'))}
}
