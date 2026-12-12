package interop

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func rawSHA256Digest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// writeRawManifestFixture menulis dua berkas payload .bin dan satu
// manifest raw v1 yang menunjuk keduanya. Tensor a.weight (f32 LE,
// offset 16), b.weight (i16 BE, offset 32) di shard-a.bin, dan
// c.weight (f64 LE, offset 0) di shard-b.bin.
func writeRawManifestFixture(t *testing.T) (manifestPath string, dir string, payloadA []byte, tensorBPayload []byte) {
	t.Helper()
	dir = t.TempDir()
	aPayload := make([]byte, 16)
	for i, v := range []float32{1, 2, 3, 4} {
		binary.LittleEndian.PutUint32(aPayload[i*4:], math.Float32bits(v))
	}
	bSlice := make([]byte, 6)
	for i, v := range []int16{1, 2, -1} {
		binary.BigEndian.PutUint16(bSlice[i*2:], uint16(v))
	}
	shardA := make([]byte, 64)
	copy(shardA[16:], aPayload)
	copy(shardA[32:], bSlice)
	cPayload := make([]byte, 16)
	for i, v := range []float64{1.5, -2.5} {
		binary.LittleEndian.PutUint64(cPayload[i*8:], math.Float64bits(v))
	}
	shardB := append([]byte(nil), cPayload...)
	if err := os.WriteFile(filepath.Join(dir, "shard-a.bin"), shardA, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "shard-b.bin"), shardB, 0o600); err != nil {
		t.Fatal(err)
	}
	manifest := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files: []RawTensorManifestFile{
			{Name: "shard-a.bin", SizeBytes: int64(len(shardA)), SHA256: rawSHA256Digest(shardA)},
			{Name: "shard-b.bin", SizeBytes: int64(len(shardB)), SHA256: rawSHA256Digest(shardB)},
		},
		Tensors: []RawTensorManifestTensor{
			{Name: "a.weight", File: "shard-a.bin", DType: "float32", Shape: []int64{2, 2}, Layout: "contiguous", ByteOrder: "little", ByteOffset: 16, ByteSize: 16, SHA256: rawSHA256Digest(aPayload)},
			{Name: "b.weight", File: "shard-a.bin", DType: "int16", Shape: []int64{3}, Layout: "contiguous", ByteOrder: "big", ByteOffset: 32, ByteSize: 6, SHA256: rawSHA256Digest(bSlice)},
			{Name: "c.weight", File: "shard-b.bin", DType: "float64", Shape: []int64{2}, Layout: "contiguous", ByteOrder: "little", ByteOffset: 0, ByteSize: 16, SHA256: rawSHA256Digest(cPayload)},
		},
	}
	data, err := MarshalRawTensorManifest(manifest, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("MarshalRawTensorManifest fixture: %v", err)
	}
	manifestPath = filepath.Join(dir, "model.raw.json")
	if err := os.WriteFile(manifestPath, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return manifestPath, dir, shardA, bSlice
}

func TestRawManifestAdapterInspectOpenReadAndLifecycle(t *testing.T) {
	manifestPath, _, _, _ := writeRawManifestFixture(t)
	adapter, err := NewDefaultRawTensorArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	insp, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: manifestPath})
	if err != nil {
		t.Fatal(err)
	}
	if insp.Detection.Format != ArtifactFormatRawManifest || insp.Detection.Version != 1 {
		t.Fatalf("detection = %+v, want raw-manifest v1", insp.Detection)
	}
	if insp.TensorManifest == nil || len(insp.TensorManifest.Tensors) != 3 || len(insp.Manifest.Files) != 2 {
		t.Fatalf("inspection = %+v", insp.TensorManifest)
	}
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: manifestPath})
	if err != nil {
		t.Fatal(err)
	}
	storageHandle := handle.(StorageArtifactHandle)
	gotA, err := storageHandle.ReadTensor(context.Background(), "a.weight")
	if err != nil {
		t.Fatal(err)
	}
	valuesA, err := tensor.Read[float32](gotA)
	if err != nil {
		t.Fatal(err)
	}
	if valuesA[0] != 1 || valuesA[3] != 4 {
		t.Fatalf("a values = %v, want [1 2 3 4]", valuesA)
	}
	gotB, err := storageHandle.ReadTensor(context.Background(), "b.weight")
	if err != nil {
		t.Fatal(err)
	}
	valuesB, err := tensor.Read[int16](gotB)
	if err != nil {
		t.Fatal(err)
	}
	if valuesB[0] != 1 || valuesB[1] != 2 || valuesB[2] != -1 {
		t.Fatalf("b values = %v, want big-endian [1 2 -1]", valuesB)
	}
	_ = gotB.Close()
	if _, err := storageHandle.ReadTensor(context.Background(), "missing"); !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("missing error = %v, want ErrMissingWeights", err)
	}
	if err := handle.Close(); err != nil {
		t.Fatal(err)
	}
	if err := handle.Close(); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	// Tensor owned tetap sah setelah handle ditutup.
	if values, err := tensor.Read[float32](gotA); err != nil || values[2] != 3 {
		t.Fatalf("retained tensor after close = %v/%v, want usable [.. 3 ..]", values, err)
	}
	_ = gotA.Close()
	if _, err := storageHandle.ReadTensor(context.Background(), "a.weight"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("read after close error = %v, want ErrInvalidState", err)
	}

	// Registry: tanpa override, JSON generik bukan bukti raw; dengan
	// override raw-manifest handle terbuka lewat deteksi override.
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := DetectArtifactFile(manifestPath, "", DefaultArtifactContractLimits()); err == nil {
		t.Fatal("raw manifest without override must not be content-detected")
	}
	regHandle, err := OpenArtifact(context.Background(), registry, ArtifactLocator{Path: manifestPath, FormatOverride: ArtifactFormatRawManifest}, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("raw via registry override: %v", err)
	}
	defer regHandle.Close()
	gotC, err := regHandle.(StorageArtifactHandle).ReadTensor(context.Background(), "c.weight")
	if err != nil {
		t.Fatal(err)
	}
	defer gotC.Close()
	valuesC, err := tensor.Read[float64](gotC)
	if err != nil {
		t.Fatal(err)
	}
	if valuesC[0] != 1.5 || valuesC[1] != -2.5 {
		t.Fatalf("c values = %v, want [1.5 -2.5]", valuesC)
	}
}

func TestRawManifestIntegrityRejections(t *testing.T) {
	adapter, err := NewDefaultRawTensorArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	// 1) Payload diubah sebelum Open: SHA berkas penuh menolak.
	manifestPath, dir, shardA, _ := writeRawManifestFixture(t)
	tampered := append([]byte(nil), shardA...)
	tampered[16] ^= 0xFF
	if err := os.WriteFile(filepath.Join(dir, "shard-a.bin"), tampered, 0o600); err != nil {
		t.Fatal(err)
	}
	if handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: manifestPath}); handle != nil || !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("tampered payload Open = %v/%v, want nil/ErrIntegrityMismatch", handle, err)
	}
}

// Payload diubah setelah Open (ukuran tetap): SHA rentang tensor
// menolak tensor itu tanpa tensor parsial, tensor lain utuh. Di
// Windows, mmap yang sedang terbuka menolak penulisan dari proses
// lain pada sharing file, sehingga mutasi setelah Open memang tidak
// dapat dilakukan terhadap handle yang sama; jalur checksum rentang
// tetap teruji penuh di platform yang mengizinkan mutasi (Linux CI).
func TestRawManifestTensorChecksumAfterOpenTamper(t *testing.T) {
	adapter, err := NewDefaultRawTensorArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	manifestPath2, dir2, _, _ := writeRawManifestFixture(t)
	handle, err := adapter.Open(context.Background(), ArtifactLocator{Path: manifestPath2})
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	payloadPath := filepath.Join(dir2, "shard-a.bin")
	data, err := os.ReadFile(payloadPath)
	if err != nil {
		t.Fatal(err)
	}
	data[33] ^= 0xFF // byte kedua nilai pertama b.weight (rentang 32..38)
	if err := os.WriteFile(payloadPath, data, 0o600); err != nil {
		t.Logf("tamper-after-open write blocked by platform file sharing (%v); checksum path exercised where mutation is permitted", err)
		return
	}
	storageHandle := handle.(StorageArtifactHandle)
	if got, err := storageHandle.ReadTensor(context.Background(), "b.weight"); got != nil || !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("tampered tensor read = %v/%v, want nil/ErrIntegrityMismatch", got, err)
	}
	gotA, err := storageHandle.ReadTensor(context.Background(), "a.weight")
	if err != nil {
		t.Fatalf("untampered tensor after tampered sibling: %v", err)
	}
	_ = gotA.Close()
}

func FuzzRawTensorManifest(f *testing.F) {
	valid := RawTensorManifest{
		SchemaVersion: RawTensorManifestSchemaVersion,
		Format:        RawTensorManifestFormat,
		Files:         []RawTensorManifestFile{{Name: "p.bin", SizeBytes: 4, SHA256: rawSHA256Digest([]byte{1, 2, 3, 4})}},
		Tensors:       []RawTensorManifestTensor{{Name: "w", File: "p.bin", DType: "float32", Shape: []int64{1}, Layout: "contiguous", ByteOrder: "little", ByteOffset: 0, ByteSize: 4, SHA256: rawSHA256Digest([]byte{1, 2, 3, 4})}},
	}
	data, err := MarshalRawTensorManifest(valid, DefaultArtifactContractLimits())
	if err != nil {
		f.Fatal(err)
	}
	f.Add(data)
	f.Add([]byte{})
	f.Add([]byte(`{"schema_version":1}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		manifest, err := ParseRawTensorManifest(data, DefaultArtifactContractLimits())
		if err != nil {
			return
		}
		if err := manifest.Validate(DefaultArtifactContractLimits()); err != nil {
			t.Fatalf("accepted manifest does not validate: %v", err)
		}
	})
}

func TestRawManifestValidationRejections(t *testing.T) {
	limits := DefaultArtifactContractLimits()
	manifestPath, dir, _, _ := writeRawManifestFixture(t)
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	// Field JSON asing ditolak parser ketat.
	withExtra := strings.Replace(string(raw), `"schema_version":1`, `"schema_version":1,"surprise":true`, 1)
	if withExtra == string(raw) {
		t.Fatal("fixture replacement did not apply")
	}
	if _, err := ParseRawTensorManifest([]byte(withExtra), limits); err == nil {
		t.Fatal("unknown manifest field must be rejected")
	}
	// Versi skema lain ditolak sebagai unsupported version.
	v2 := strings.Replace(string(raw), `"schema_version":1`, `"schema_version":2`, 1)
	if _, err := ParseRawTensorManifest([]byte(v2), limits); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("schema v2 error = %v, want ErrUnsupportedSerializationVersion", err)
	}
	// Offset di luar berkas dan overlap tanpa alias ditolak oleh
	// validasi manifest kanonik bersama.
	base, err := ParseRawTensorManifest(raw, limits)
	if err != nil {
		t.Fatal(err)
	}
	outOfRange := *base
	outOfRange.Tensors = append([]RawTensorManifestTensor(nil), base.Tensors...)
	outOfRange.Tensors[0].ByteOffset = 1 << 20
	if err := outOfRange.Validate(limits); err == nil {
		t.Fatal("out-of-range offset must be rejected")
	}
	overlap := *base
	overlap.Tensors = append([]RawTensorManifestTensor(nil), base.Tensors...)
	overlap.Tensors[1].ByteOffset = 16
	overlap.Tensors[1].ByteSize = 16
	overlap.Tensors[1].DType = "float32"
	overlap.Tensors[1].Shape = []int64{2, 2}
	overlap.Tensors[1].ByteOrder = "little"
	if err := overlap.Validate(limits); err == nil {
		t.Fatal("overlapping ranges without shared alias must be rejected")
	}
	// Alias identik (tied) pada rentang yang sama sah.
	aliased := *base
	aliasCopy := base.Tensors[0]
	aliasCopy.Name = "a.weight.tied"
	aliasCopy.AliasID = "tied-a"
	original := base.Tensors[0]
	original.AliasID = "tied-a"
	aliased.Tensors = []RawTensorManifestTensor{original, aliasCopy, base.Tensors[1], base.Tensors[2]}
	if err := aliased.Validate(limits); err != nil {
		t.Fatalf("identical-range shared-alias manifest must validate: %v", err)
	}
	// Dtype tak dikenal dan offset tak selaras ditolak.
	badDType := *base
	badDType.Tensors = append([]RawTensorManifestTensor(nil), base.Tensors...)
	badDType.Tensors[0].DType = "float128"
	if err := badDType.Validate(limits); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("unknown dtype error = %v, want ErrUnsupportedDType", err)
	}
	unaligned := *base
	unaligned.Tensors = append([]RawTensorManifestTensor(nil), base.Tensors...)
	unaligned.Tensors[0].ByteOffset = 18
	if err := unaligned.Validate(limits); err == nil {
		t.Fatal("misaligned offset must be rejected")
	}
	// Payload .bin polos tanpa manifest tidak pernah dibuka sebagai
	// raw: sufiks bukan kontrak (adapter menolak parse JSON).
	adapter, err := NewDefaultRawTensorArtifactAdapter()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := adapter.Inspect(context.Background(), ArtifactLocator{Path: filepath.Join(dir, "shard-a.bin"), FormatOverride: ArtifactFormatRawManifest}); err == nil {
		t.Fatal("payload .bin pointed at raw adapter must be rejected")
	}
}
