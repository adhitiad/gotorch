package interop

import (
	"bytes"
	"fmt"
	"go/format"
	"os"
	"path/filepath"
	"sort"
	"testing"
)

// Generator korpus fixture T43.1. Jalankan hanya saat byte fixture atau
// pin berubah:
//
//	GOTORCH_UPDATE_FIXTURE_CORPUS=1 go test ./src/interop -run TestWriteInteropFixtureCorpus -count=1
//
// Generator menulis byte fixture deterministik, menghitung SHA-256, lalu
// menulis ulang berkas record di src/interop/fixture_corpus_records_*.go.
// Fixture unduhan tidak pernah ditulis; hanya pin yang dihasilkan.

type fixtureCorpusSpec struct {
	group string
	meta  FixtureRecord
	build func(t *testing.T, root string) []FixtureFile
}

func generatedFixtureSpec(id string, format ArtifactFormatID, kind FixtureKind, expectation FixtureExpectation, notes string, build func(t *testing.T, root string) []FixtureFile) fixtureCorpusSpec {
	group := "containers"
	switch format {
	case ArtifactFormatNPY, ArtifactFormatNPZ, ArtifactFormatRawManifest:
		group = "arrays"
	case ArtifactFormatONNX:
		group = "graphs"
	}
	return fixtureCorpusSpec{
		group: group,
		meta: FixtureRecord{
			ID: id, Format: format, Kind: kind,
			Availability: FixtureCommitted, Expectation: expectation,
			Producer: "gotorch-fixture-gen", ProducerVersion: "1",
			License: "MIT", SourceRevision: "synthetic:gotorch-fixture-gen-1",
			Notes: notes,
		},
		build: build,
	}
}

func migrationFixtureSpec(id, producer, producerVersion, revision, notes string, files []string) fixtureCorpusSpec {
	return fixtureCorpusSpec{
		group: "migrations",
		meta: FixtureRecord{
			ID: id, Format: ArtifactFormatSafetensors, Kind: FixtureKindValid,
			Availability: FixtureCommitted, Expectation: FixtureExpectedAccepted,
			Producer: producer, ProducerVersion: producerVersion,
			License: "Apache-2.0", SourceRevision: revision, Notes: notes,
		},
		build: func(t *testing.T, root string) []FixtureFile {
			t.Helper()
			pins := make([]FixtureFile, 0, len(files))
			for _, rel := range files {
				pins = append(pins, pinExistingFixture(t, root, rel))
			}
			return pins
		},
	}
}

func downloadFixtureSpec(id, producer, producerVersion, revision, url, cachePath, sha string, size int64, notes string) fixtureCorpusSpec {
	return fixtureCorpusSpec{
		group: "downloads",
		meta: FixtureRecord{
			ID: id, Format: ArtifactFormatSafetensors, Kind: FixtureKindValid,
			Availability: FixtureDownload, Expectation: FixtureExpectedNotRun,
			Producer: producer, ProducerVersion: producerVersion,
			License: "Apache-2.0", SourceRevision: revision,
			SourceURL: url, Notes: notes,
			Files: []FixtureFile{{Path: cachePath, SizeBytes: size, SHA256: sha}},
		},
	}
}

func fixtureCorpusSpecs() []fixtureCorpusSpec {
	return []fixtureCorpusSpec{
		generatedFixtureSpec("safetensors/single-f32", ArtifactFormatSafetensors, FixtureKindValid, FixtureExpectedAccepted, "",
			buildSafetensorsSingle),
		generatedFixtureSpec("safetensors/indexed-shards", ArtifactFormatSafetensors, FixtureKindValid, FixtureExpectedAccepted, "",
			buildSafetensorsSharded),
		generatedFixtureSpec("safetensors/truncated", ArtifactFormatSafetensors, FixtureKindTruncated, FixtureExpectedRejectedInspect,
			"Payload dipotong empat byte sehingga offset header melewati akhir berkas.", buildSafetensorsTruncated),
		generatedFixtureSpec("safetensors/malformed-header", ArtifactFormatSafetensors, FixtureKindMalformed, FixtureExpectedRejectedInspect,
			"Header JSON tidak valid setelah panjang header little-endian.", buildSafetensorsMalformedHeader),
		generatedFixtureSpec("safetensors/overlapping-offsets", ArtifactFormatSafetensors, FixtureKindAdversarial, FixtureExpectedRejectedInspect,
			"Dua tensor mengklaim rentang payload yang sama; alias lintas tensor tidak sah di SafeTensors.", buildSafetensorsOverlappingOffsets),

		generatedFixtureSpec("gguf/tiny-v3", ArtifactFormatGGUF, FixtureKindValid, FixtureExpectedAccepted, "",
			buildGGUFValid),
		generatedFixtureSpec("gguf/truncated", ArtifactFormatGGUF, FixtureKindTruncated, FixtureExpectedRejectedInspect,
			"Magic dan versi utuh tetapi payload tensor dipotong.", buildGGUFTruncated),
		generatedFixtureSpec("gguf/unsupported-version", ArtifactFormatGGUF, FixtureKindUnsupported, FixtureExpectedRejectedInspect,
			"Versi kontainer 99 di luar rentang parser 2..3.", buildGGUFUnsupportedVersion),
		generatedFixtureSpec("gguf/huge-tensor-count", ArtifactFormatGGUF, FixtureKindOversized, FixtureExpectedRejectedInspect,
			"Header menyatakan 2^40 tensor; parser wajib menolak sebelum alokasi.", buildGGUFHugeTensorCount),

		generatedFixtureSpec("native/tiny-state", ArtifactFormatNative, FixtureKindValid, FixtureExpectedAccepted, "",
			buildNativeValid),
		generatedFixtureSpec("native/digest-mismatch", ArtifactFormatNative, FixtureKindAdversarial, FixtureExpectedRejectedInspect,
			"Byte payload diubah setelah digest header dihitung; integritas wajib gagal.", buildNativeDigestMismatch),

		generatedFixtureSpec("npy/tiny-f32-v1", ArtifactFormatNPY, FixtureKindValid, FixtureExpectedAccepted, "",
			buildNPYValidV1),
		generatedFixtureSpec("npy/tiny-f64-v2", ArtifactFormatNPY, FixtureKindValid, FixtureExpectedAccepted, "",
			buildNPYValidV2),
		generatedFixtureSpec("npy/fortran-f32", ArtifactFormatNPY, FixtureKindValid, FixtureExpectedAccepted, "",
			buildNPYFortran),
		generatedFixtureSpec("npy/object-dtype", ArtifactFormatNPY, FixtureKindUnsupported, FixtureExpectedRejectedInspect,
			"Deskriptor dtype object ('|O') tidak didukung; dtype object/pickle tidak pernah diurai.", buildNPYObjectDType),
		generatedFixtureSpec("npy/shape-overflow", ArtifactFormatNPY, FixtureKindAdversarial, FixtureExpectedRejectedInspect,
			"Shape 2^62 x 8 membuat numel melewati int64 dan wajib ditolak sebelum alokasi.", buildNPYShapeOverflow),

		generatedFixtureSpec("npz/tiny-two-arrays", ArtifactFormatNPZ, FixtureKindValid, FixtureExpectedAccepted, "",
			buildNPZValid),
		generatedFixtureSpec("npz/lying-uncompressed-size", ArtifactFormatNPZ, FixtureKindAdversarial, FixtureExpectedRejectedInspect,
			"Header zip menyatakan ukuran dekompresi 2^30 byte untuk entri yang jauh lebih kecil.", buildNPZLyingUncompressedSize),
		generatedFixtureSpec("npz/path-traversal-entry", ArtifactFormatNPZ, FixtureKindAdversarial, FixtureExpectedRejectedInspect,
			"Nama entri '../escape.npy' mencoba keluar dari direktori arsip.", buildNPZPathTraversal),
		generatedFixtureSpec("npz/non-npy-entry", ArtifactFormatNPZ, FixtureKindUnsupported, FixtureExpectedRejectedInspect,
			"Arsip berisi entri non-.npy; hanya entri .npy polos yang diterima.", buildNPZNonNPYEntry),
		generatedFixtureSpec("ambiguous/opaque-container", ArtifactFormatNPZ, FixtureKindAmbiguous, FixtureExpectedRejectedInspect,
			"Zip generik tanpa entri .npy harus tetap ambigu tanpa override eksplisit.", buildAmbiguousZip),

		generatedFixtureSpec("raw/tiny", ArtifactFormatRawManifest, FixtureKindValid, FixtureExpectedAccepted, "",
			buildRawTiny),
		generatedFixtureSpec("raw/bad-digest", ArtifactFormatRawManifest, FixtureKindAdversarial, FixtureExpectedRejectedOpen,
			"Manifest dan ukuran benar tetapi byte payload tidak cocok dengan digest; Open wajib gagal.", buildRawBadDigest),
		generatedFixtureSpec("raw/path-traversal", ArtifactFormatRawManifest, FixtureKindAdversarial, FixtureExpectedRejectedInspect,
			"Nama berkas payload '../escape.bin' ditolak validasi manifest.", buildRawPathTraversal),
		generatedFixtureSpec("raw/oversized-declaration", ArtifactFormatRawManifest, FixtureKindOversized, FixtureExpectedRejectedInspect,
			"Tensor menyatakan 2^40 elemen dan 2^42 byte pada berkas 8 byte.", buildRawOversizedTensor),
		generatedFixtureSpec("raw/unsupported-schema", ArtifactFormatRawManifest, FixtureKindUnsupported, FixtureExpectedRejectedInspect,
			"schema_version 2 di luar skema raw v1 yang didukung.", buildRawUnsupportedSchema),

		generatedFixtureSpec("onnx/tiny-add", ArtifactFormatONNX, FixtureKindValid, FixtureExpectedAccepted, "",
			buildONNXValid),
		generatedFixtureSpec("onnx/malformed", ArtifactFormatONNX, FixtureKindMalformed, FixtureExpectedRejectedInspect,
			"Protobuf terpotong dengan panjang field melewati akhir berkas.", buildONNXMalformed),
		generatedFixtureSpec("onnx/external-data", ArtifactFormatONNX, FixtureKindUnsupported, FixtureExpectedRejectedInspect,
			"Initializer memakai data_location EXTERNAL; adapter kontrak menolak data eksternal.", buildONNXExternalData),

		migrationFixtureSpec("migrations/pytorch-state-dict", "pytorch", "2.12.0+cpu",
			"synthetic:pytorch:tiny-state-dict:3982ffccd440",
			"State dict PyTorch hasil konverter terpin; bukti tensor L2, bukan assembly model L3.",
			[]string{
				"src/interop/testdata/pytorch-checkpoint/state_dict.conversion.json",
				"src/interop/testdata/pytorch-checkpoint/state_dict.pt",
				"src/interop/testdata/pytorch-checkpoint/state_dict.safetensors",
			}),
		migrationFixtureSpec("migrations/pytorch-lightning-checkpoint", "pytorch", "2.12.0+cpu",
			"synthetic:pytorch:tiny-training-checkpoint:ff256ddb88c7",
			"Checkpoint bergaya Lightning dengan state optimizer; hanya model state yang dikonversi.",
			[]string{
				"src/interop/testdata/pytorch-checkpoint/lightning.ckpt",
				"src/interop/testdata/pytorch-checkpoint/lightning.conversion.json",
				"src/interop/testdata/pytorch-checkpoint/lightning.safetensors",
			}),
		migrationFixtureSpec("migrations/tensorflow-checkpoint", "tensorflow", "2.22.0",
			"synthetic:tensorflow:tiny-tensorflow:3ad57b1dc845",
			"TF V2 bundle hasil konverter terpin; object graph dan save_counter dilewati.",
			[]string{
				"src/interop/testdata/tensorflow-checkpoint/checkpoint",
				"src/interop/testdata/tensorflow-checkpoint/model-1.data-00000-of-00001",
				"src/interop/testdata/tensorflow-checkpoint/model-1.index",
				"src/interop/testdata/tensorflow-checkpoint/model.conversion.json",
				"src/interop/testdata/tensorflow-checkpoint/model.safetensors",
			}),
		migrationFixtureSpec("migrations/jax-orbax-checkpoint", "jax", "0.12.1",
			"synthetic:jax:tiny-jax-flax:13a33ef0dfa7",
			"Checkpoint Orbax 0.12.13 / Flax 0.12.12 terpin dengan prefiks params/; langkah training dilewati.",
			[]string{
				"src/interop/testdata/jax-checkpoint/checkpoint/_CHECKPOINT_METADATA",
				"src/interop/testdata/jax-checkpoint/checkpoint/_METADATA",
				"src/interop/testdata/jax-checkpoint/checkpoint/commit_success.txt",
				"src/interop/testdata/jax-checkpoint/checkpoint/d/7bf668dbf32e70633479f2cf21c62593",
				"src/interop/testdata/jax-checkpoint/checkpoint/manifest.ocdbt",
				"src/interop/testdata/jax-checkpoint/checkpoint/ocdbt.process_0/d/9065a0b5d0a5a39294e00e83953bce8b",
				"src/interop/testdata/jax-checkpoint/checkpoint/ocdbt.process_0/d/df6a8d6bd6e8faca066682489b12baad",
				"src/interop/testdata/jax-checkpoint/checkpoint/ocdbt.process_0/d/efc4968cb1132f58d85e33af1783e45e",
				"src/interop/testdata/jax-checkpoint/checkpoint/ocdbt.process_0/d/fdfea54b1f43c90f7bcecb98785eff75",
				"src/interop/testdata/jax-checkpoint/checkpoint/ocdbt.process_0/manifest.ocdbt",
				"src/interop/testdata/jax-checkpoint/model.conversion.json",
				"src/interop/testdata/jax-checkpoint/model.safetensors",
			}),
		migrationFixtureSpec("migrations/mlx-package", "mlx", "0.32.5",
			"synthetic:mlx:tiny-mlx:793e93a24bd8",
			"Paket MLX 0.32.5 sintetis karena wheel MLX tidak dapat dimuat di host Windows; data-only.",
			[]string{
				"src/interop/testdata/mlx-checkpoint/config.json",
				"src/interop/testdata/mlx-checkpoint/model.conversion.json",
				"src/interop/testdata/mlx-checkpoint/model.safetensors",
				"src/interop/testdata/mlx-checkpoint/weights.safetensors",
			}),

		downloadFixtureSpec("download/qwen2.5-0.5b-instruct-base", "Qwen", "Qwen2.5-0.5B-Instruct",
			"7ae557604adf67be50417f59c2c2f167def9a775",
			"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors",
			"base/model.safetensors", "sha256:fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe", 988097824,
			"Referensi BF16 untuk paritas kuantisasi T41; tidak di-vendor, unduh ke GOTORCH_T41_FIXTURE_DIR/base/."),
		downloadFixtureSpec("download/qwen2.5-0.5b-instruct-gptq-int4", "Qwen (AutoGPTQ export)", "Qwen2.5-0.5B-Instruct-GPTQ-Int4",
			"c34a4a91629f09f73a285f32dbd26106b033c654",
			"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4/resolve/c34a4a91629f09f73a285f32dbd26106b033c654/model.safetensors",
			"gptq/model.safetensors", "sha256:44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a", 459383592,
			"GPTQ 4-bit g128 sym qzeros output-packed; tidak di-vendor, unduh ke GOTORCH_T41_FIXTURE_DIR/gptq/."),
		downloadFixtureSpec("download/qwen2.5-0.5b-instruct-awq", "Qwen (llm-awq export)", "Qwen2.5-0.5B-Instruct-AWQ",
			"db09cd27ead7fee40cdee309693cf83601b9c899",
			"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-AWQ/resolve/db09cd27ead7fee40cdee309693cf83601b9c899/model.safetensors",
			"awq/model.safetensors", "sha256:c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b", 730652248,
			"AWQ GEMM 4-bit g128 zero-point; tidak di-vendor, unduh ke GOTORCH_T41_FIXTURE_DIR/awq/."),
		downloadFixtureSpec("download/qwen2.5-0.5b-instruct-exl2", "cgus (ExLlamaV2 0.2.4 export)", "Qwen2.5-0.5B-Instruct-exl2",
			"658760235749b52278d7dbc7523626b6dd32fc8c",
			"https://huggingface.co/cgus/Qwen2.5-0.5B-Instruct-exl2/resolve/658760235749b52278d7dbc7523626b6dd32fc8c/output.safetensors",
			"exl2/output.safetensors", "sha256:169b98d8f6c82690a2dd9b06789b2b802c466d81d820e3fce020b140e0f35207", 563693276,
			"EXL2 variable-bit (q_groups-derived), head_bits 6; tidak di-vendor, unduh ke GOTORCH_T41_FIXTURE_DIR/exl2/."),
	}
}

func TestWriteInteropFixtureCorpus(t *testing.T) {
	if os.Getenv(fixtureCorpusUpdateEnv) != "1" {
		t.Skipf("%s not set; T43.1 fixture corpus is pinned and not rewritten by default", fixtureCorpusUpdateEnv)
	}
	root := fixtureCorpusRepoRoot(t)
	specs := fixtureCorpusSpecs()
	groupOf := make(map[string]string, len(specs))
	records := make([]FixtureRecord, 0, len(specs))
	for _, spec := range specs {
		if _, duplicate := groupOf[spec.meta.ID]; duplicate {
			t.Fatalf("duplicate fixture id %q", spec.meta.ID)
		}
		groupOf[spec.meta.ID] = spec.group
		record := spec.meta.Clone()
		if spec.build != nil {
			record.Files = spec.build(t, root)
		}
		sort.Slice(record.Files, func(i, j int) bool { return record.Files[i].Path < record.Files[j].Path })
		record.Entry = fixtureCorpusEntry(t, record.ID, record.Files)
		records = append(records, record)
	}
	sort.Slice(records, func(i, j int) bool { return records[i].ID < records[j].ID })
	corpus := FixtureCorpus{SchemaVersion: FixtureCorpusSchemaVersion, Fixtures: records}
	if err := corpus.Validate(); err != nil {
		t.Fatalf("generated fixture corpus invalid: %v", err)
	}
	groups := map[string][]FixtureRecord{}
	for _, record := range records {
		group := groupOf[record.ID]
		groups[group] = append(groups[group], record)
	}
	for group, groupRecords := range groups {
		writeFixtureCorpusRecordFile(t, root, group, groupRecords)
	}
	if err := os.WriteFile(filepath.Join(root, filepath.FromSlash(FixtureCorpusReadmePath)), []byte(RenderFixtureCorpusReadme(corpus)), 0o644); err != nil {
		t.Fatalf("write fixture corpus README: %v", err)
	}
	t.Logf("wrote %d fixtures across %d groups", len(records), len(groups))
}

// fixtureCorpusEntryPaths menetapkan berkas yang diumpankan ke adapter
// untuk fixture multi-berkas. Fixture satu berkas memakai berkas itu
// sendiri.
var fixtureCorpusEntryPaths = map[string]string{
	"safetensors/indexed-shards":              corpusRel("safetensors", "indexed", shardedFile1),
	"raw/tiny":                                corpusRel("raw", "tiny", "manifest.json"),
	"raw/bad-digest":                          corpusRel("raw", "bad-digest", "manifest.json"),
	"raw/path-traversal":                      corpusRel("raw", "path-traversal", "manifest.json"),
	"raw/oversized-declaration":               corpusRel("raw", "oversized-declaration", "manifest.json"),
	"raw/unsupported-schema":                  corpusRel("raw", "unsupported-schema", "manifest.json"),
	"migrations/pytorch-state-dict":           "src/interop/testdata/pytorch-checkpoint/state_dict.safetensors",
	"migrations/pytorch-lightning-checkpoint": "src/interop/testdata/pytorch-checkpoint/lightning.safetensors",
	"migrations/tensorflow-checkpoint":        "src/interop/testdata/tensorflow-checkpoint/model.safetensors",
	"migrations/jax-orbax-checkpoint":         "src/interop/testdata/jax-checkpoint/model.safetensors",
	"migrations/mlx-package":                  "src/interop/testdata/mlx-checkpoint/model.safetensors",
}

func fixtureCorpusEntry(t *testing.T, id string, files []FixtureFile) string {
	t.Helper()
	if entry, ok := fixtureCorpusEntryPaths[id]; ok {
		return entry
	}
	if len(files) != 1 {
		t.Fatalf("fixture %q has %d files; add its adapter entry path to fixtureCorpusEntryPaths", id, len(files))
	}
	return files[0].Path
}

var fixtureCorpusRecordVars = map[string]string{
	"containers": "fixtureCorpusContainerRecords",
	"arrays":     "fixtureCorpusArrayRecords",
	"graphs":     "fixtureCorpusGraphRecords",
	"migrations": "fixtureCorpusMigrationRecords",
	"downloads":  "fixtureCorpusDownloadRecords",
}

func writeFixtureCorpusRecordFile(t *testing.T, root, group string, records []FixtureRecord) {
	t.Helper()
	varName, ok := fixtureCorpusRecordVars[group]
	if !ok {
		t.Fatalf("fixture corpus group %q has no record variable", group)
	}
	var buf bytes.Buffer
	buf.WriteString("// Code generated by TestWriteInteropFixtureCorpus; DO NOT EDIT.\n\npackage interop\n\n")
	fmt.Fprintf(&buf, "var %s = []FixtureRecord{\n", varName)
	for _, record := range records {
		writeFixtureRecordLiteral(&buf, record)
	}
	buf.WriteString("}\n")
	formatted, err := format.Source(buf.Bytes())
	if err != nil {
		t.Fatalf("format generated fixture record %s: %v", group, err)
	}
	rel := filepath.ToSlash(filepath.Join("src", "interop", "fixture_corpus_records_"+group+".go"))
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.WriteFile(full, formatted, 0o644); err != nil {
		t.Fatalf("write generated fixture record %s: %v", rel, err)
	}
}
