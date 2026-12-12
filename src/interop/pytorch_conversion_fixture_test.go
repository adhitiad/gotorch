package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// expectedPyTorchGoldenTensor adalah ekspektasi nilai golden fixture: nama,
// bentuk, dtype, dan digest payload mentah. Digest payload mengikat nilai
// tensor byte demi byte, jadi perubahan nilai apa pun menggagalkan test.
type expectedPyTorchGoldenTensor struct {
	name    string
	shape   []int64
	dtype   string
	payload string
}

type pyTorchGoldenFixture struct {
	name      string
	source    string
	output    string
	record    string
	recordID  string
	dialect   PyTorchSourceDialect
	artifact  string
	tensors   []expectedPyTorchGoldenTensor
	aliases   []PyTorchConversionAlias
	skipped   []PyTorchSkippedKey
	byteOrder string
}

func goldenPyTorchFixtures() []pyTorchGoldenFixture {
	return []pyTorchGoldenFixture{
		{
			name:     "state dict with tied embeddings",
			source:   "state_dict.pt",
			output:   "state_dict.safetensors",
			record:   "state_dict.conversion.json",
			recordID: "pytorch:tiny-state-dict:3982ffccd440",
			dialect:  PyTorchSourceStateDictZip,
			artifact: "tiny-state-dict",
			tensors: []expectedPyTorchGoldenTensor{
				{
					name:    "model.embed_tokens.weight",
					shape:   []int64{4, 3},
					dtype:   "float32",
					payload: "3d172884c0f67c5c57842735bbb4f97a6d240220e9646d2b469145af1ad93f17",
				},
				{
					name:    "model.layers.0.self_attn.q_proj.weight",
					shape:   []int64{3, 3},
					dtype:   "bfloat16",
					payload: "a2b2badb5b58e6482b0a813c953411e4b2e71264d784d43034fcf91a2d103b6b",
				},
				{
					name:    "model.lm_head.weight",
					shape:   []int64{4, 3},
					dtype:   "float32",
					payload: "3d172884c0f67c5c57842735bbb4f97a6d240220e9646d2b469145af1ad93f17",
				},
				{
					name:    "model.norm.weight",
					shape:   []int64{3},
					dtype:   "float32",
					payload: "c23888948d5d7b6e79f08608b60adabeb993db51b3dc234df30b048900281da6",
				},
				{
					name:    "model.rotary.inv_freq",
					shape:   []int64{2},
					dtype:   "float32",
					payload: "b09540ff36f486fafd91acb451c6d92cc0c31ab1e9f4379a9342bc0cc88df1a6",
				},
			},
			aliases: []PyTorchConversionAlias{
				{
					AliasID: "tied0",
					Tensors: []string{"model.embed_tokens.weight", "model.lm_head.weight"},
				},
			},
		},
		{
			name:     "lightning-shaped training checkpoint",
			source:   "lightning.ckpt",
			output:   "lightning.safetensors",
			record:   "lightning.conversion.json",
			recordID: "pytorch:tiny-training-checkpoint:ff256ddb88c7",
			dialect:  PyTorchSourceTrainingCheckpointZip,
			artifact: "tiny-training-checkpoint",
			tensors: []expectedPyTorchGoldenTensor{
				{
					name:    "model.embed_tokens.weight",
					shape:   []int64{2, 3},
					dtype:   "float32",
					payload: "e2c0a71510b5394df7773b63fb5f54372b84c3564e67811bde7d665be227976d",
				},
				{
					name:    "model.layers.0.mlp.up_proj.weight",
					shape:   []int64{3, 3},
					dtype:   "float32",
					payload: "eb5e38fa46a224f60e7f401997b8dd9a12122f6e7168ab3a5fa1598d3c7a5c93",
				},
				{
					name:    "model.norm.weight",
					shape:   []int64{3},
					dtype:   "float32",
					payload: "7660e051b7841840e206d2231f157429bfa851be9b0aa9554ad73552cabe779c",
				},
			},
			skipped: []PyTorchSkippedKey{
				{Key: "epoch", Reason: PyTorchSkippedTrainingMetadata},
				{Key: "global_step", Reason: PyTorchSkippedTrainingMetadata},
				{Key: "hyper_parameters", Reason: PyTorchSkippedHyperParameters},
				{Key: "lr_schedulers", Reason: PyTorchSkippedSchedulerState},
				{Key: "optimizer_states", Reason: PyTorchSkippedOptimizerState},
				{Key: "pytorch-lightning_version", Reason: PyTorchSkippedTrainingMetadata},
				{Key: "rng_state", Reason: PyTorchSkippedRNGState},
			},
		},
	}
}

// TestT402GoldenPyTorchCheckpointsMatchPinnedValues memverifikasi fixture
// golden yang dihasilkan converter terpin. Test ini tidak membutuhkan Python
// atau PyTorch: ia hanya membaca record JSON ketat dan kontainer SafeTensors
// dengan parser GoTorch, lalu membandingkan kunci, bentuk, dtype, dan nilai
// payload dengan ekspektasi terpin. Paritas model tetap gate TASK_43.
func TestT402GoldenPyTorchCheckpointsMatchPinnedValues(t *testing.T) {
	dir := filepath.Join("testdata", "pytorch-checkpoint")
	options := DefaultPyTorchConversionVerificationOptions()
	for _, fixture := range goldenPyTorchFixtures() {
		t.Run(fixture.name, func(t *testing.T) {
			sourcePath := filepath.Join(dir, fixture.source)
			outputPath := filepath.Join(dir, fixture.output)
			recordPath := filepath.Join(dir, fixture.record)

			recordData, err := os.ReadFile(recordPath)
			if err != nil {
				t.Fatalf("read golden record: %v", err)
			}
			record, err := ParsePyTorchConversionRecord(recordData, options.Limits)
			if err != nil {
				t.Fatalf("parse golden record: %v", err)
			}
			if record.RecordID != fixture.recordID {
				t.Fatalf("record_id = %q, want %q", record.RecordID, fixture.recordID)
			}
			if record.Source.Dialect != fixture.dialect {
				t.Fatalf("dialect = %q, want %q", record.Source.Dialect, fixture.dialect)
			}
			if record.Output.Artifact != fixture.output || record.Output.ArtifactID != fixture.artifact {
				t.Fatalf("output = %q/%q, want %q/%q", record.Output.Artifact, record.Output.ArtifactID, fixture.output, fixture.artifact)
			}
			if !record.Output.Deterministic || len(record.Output.NondeterministicMetadata) != 0 {
				t.Fatalf("golden output must be deterministic without nondeterministic metadata")
			}
			if record.Trust.Level != PyTorchConversionTrustLocal || record.Trust.Environment != PyTorchConversionEnvironmentOperatorLocal {
				t.Fatalf("trust = %q/%q, want trusted_local/operator_local", record.Trust.Level, record.Trust.Environment)
			}

			report, err := VerifyPyTorchConversionRecord(*record, sourcePath, outputPath, options)
			if err != nil {
				t.Fatalf("verify golden conversion: %v", err)
			}
			if !report.SourceVerified {
				t.Fatalf("golden source digest was not verified")
			}
			if report.TensorCount != len(fixture.tensors) {
				t.Fatalf("verified %d tensors, want %d", report.TensorCount, len(fixture.tensors))
			}

			file, err := ReadSafetensorsFile(outputPath, options.SafetensorsLimits)
			if err != nil {
				t.Fatalf("read golden safetensors: %v", err)
			}
			if got := file.Names(); !slices.Equal(got, manifestTensorNames(fixture.tensors)) {
				t.Fatalf("safetensors names = %v, want sorted pinned names", got)
			}
			if got := record.TensorManifest.Tensors; len(got) != len(fixture.tensors) {
				t.Fatalf("record declares %d tensors, want %d", len(got), len(fixture.tensors))
			}
			for index, want := range fixture.tensors {
				got := record.TensorManifest.Tensors[index]
				if got.Name != want.name {
					t.Fatalf("tensor[%d] name = %q, want %q", index, got.Name, want.name)
				}
				if !slices.Equal(got.Shape, want.shape) {
					t.Fatalf("tensor %q shape = %v, want %v", got.Name, got.Shape, want.shape)
				}
				if got.DType != want.dtype {
					t.Fatalf("tensor %q dtype = %q, want %q", got.Name, got.DType, want.dtype)
				}
				if got.Layout != "contiguous" || got.ByteOrder != "little" || got.StorageEncoding != "raw" {
					t.Fatalf("tensor %q layout/order/encoding = %q/%q/%q", got.Name, got.Layout, got.ByteOrder, got.StorageEncoding)
				}
				raw, err := file.Bytes(got.Name)
				if err != nil {
					t.Fatalf("read tensor %q payload: %v", got.Name, err)
				}
				if digest := sha256.Sum256(raw); hex.EncodeToString(digest[:]) != want.payload {
					t.Fatalf("tensor %q payload does not match pinned values", got.Name)
				}
				if int64(len(raw)) != got.ByteSize {
					t.Fatalf("tensor %q payload is %d bytes, record declares %d", got.Name, len(raw), got.ByteSize)
				}
			}

			if !pyTorchAliasesEqual(record.Aliases, fixture.aliases) {
				t.Fatalf("aliases = %+v, want %+v", record.Aliases, fixture.aliases)
			}
			if !slices.Equal(record.SkippedKeys, fixture.skipped) {
				t.Fatalf("skipped keys = %+v, want %+v", record.SkippedKeys, fixture.skipped)
			}

			// Record harus deterministik: marshal kanonik lalu parse ulang
			// menghasilkan byte yang sama, sehingga artefak dapat dibandingkan
			// lintas regenerasi.
			encoded, err := MarshalPyTorchConversionRecord(*record, options.Limits)
			if err != nil {
				t.Fatalf("marshal golden record: %v", err)
			}
			reparsed, err := ParsePyTorchConversionRecord(encoded, options.Limits)
			if err != nil {
				t.Fatalf("reparse canonical record: %v", err)
			}
			reencoded, err := MarshalPyTorchConversionRecord(*reparsed, options.Limits)
			if err != nil {
				t.Fatalf("re-marshal canonical record: %v", err)
			}
			if string(encoded) != string(reencoded) {
				t.Fatalf("canonical record is not stable across marshal round trip")
			}
		})
	}
}

// TestT402GoldenFixturesArePinnedToTheRepository memastikan fixture golden
// benar-benar dapat dibaca dari pohon repository dan tidak diam-diam
// terlewat saat .gitignore berubah.
func TestT402GoldenFixturesArePinnedToTheRepository(t *testing.T) {
	dir := filepath.Join("testdata", "pytorch-checkpoint")
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read fixture directory: %v", err)
	}
	want := map[string]bool{
		"state_dict.pt":              false,
		"state_dict.safetensors":     false,
		"state_dict.conversion.json": false,
		"lightning.ckpt":             false,
		"lightning.safetensors":      false,
		"lightning.conversion.json":  false,
	}
	for _, entry := range entries {
		if _, ok := want[entry.Name()]; ok {
			want[entry.Name()] = true
		}
	}
	for name, found := range want {
		if !found {
			t.Fatalf("pinned fixture %q is missing from %s", name, dir)
		}
	}
}

func manifestTensorNames(tensors []expectedPyTorchGoldenTensor) []string {
	names := make([]string, len(tensors))
	for index, tensor := range tensors {
		names[index] = tensor.name
	}
	slices.Sort(names)
	return names
}

func pyTorchAliasesEqual(a, b []PyTorchConversionAlias) bool {
	if len(a) != len(b) {
		return false
	}
	for index := range a {
		if a[index].AliasID != b[index].AliasID || !slices.Equal(a[index].Tensors, b[index].Tensors) {
			return false
		}
	}
	return true
}
