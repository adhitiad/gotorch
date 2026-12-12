package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// expectedFrameworkGoldenTensor adalah ekspektasi nilai golden fixture
// framework: nama, bentuk, dtype, dan digest payload mentah.
type expectedFrameworkGoldenTensor struct {
	name    string
	shape   []int64
	dtype   string
	payload string
}

type frameworkGoldenFixture struct {
	name         string
	dir          string
	sourceSubdir string
	recordID     string
	framework    FrameworkConversionKind
	runtime      bool
	tensors      []expectedFrameworkGoldenTensor
	mappings     []FrameworkNameMapping
	skipped      []PyTorchSkippedKey
	required     []string
}

func goldenFrameworkFixtures() []frameworkGoldenFixture {
	return []frameworkGoldenFixture{
		{
			name:         "tensorflow checkpoint v2",
			dir:          "tensorflow-checkpoint",
			sourceSubdir: ".",
			recordID:     "tensorflow:tiny-tensorflow:3ad57b1dc845",
			framework:    FrameworkTensorFlow,
			runtime:      true,
			tensors: []expectedFrameworkGoldenTensor{
				{name: "model.embed_tokens", shape: []int64{2, 3}, dtype: "float32", payload: "18495ababe5d7e6a9767b5f9316d6c57007cddf06c683c835850d668fe61735d"},
				{name: "model.layers.0.q_proj", shape: []int64{2, 2}, dtype: "bfloat16", payload: "7949b791af2228b6f99b087b1322237fdb8dcf2900ca5b97a64f3fb087d0d61a"},
				{name: "model.lm_head", shape: []int64{2, 3}, dtype: "float32", payload: "ca99a99c4c11a8625f65bbc2a2dc466dbb2bd45731fdf2ba9468d4426a5ccf45"},
				{name: "model.norm", shape: []int64{3}, dtype: "float32", payload: "c23888948d5d7b6e79f08608b60adabeb993db51b3dc234df30b048900281da6"},
				{name: "step_counter", shape: []int64{1}, dtype: "int64", payload: "aae89fc0f03e2959ae4d701a80cc3915918c950b159f6abb6c92c1433b1a8534"},
			},
			mappings: []FrameworkNameMapping{
				{SourceName: "model/embed_tokens", CanonicalName: "model.embed_tokens"},
				{SourceName: "model/layers/0/q_proj", CanonicalName: "model.layers.0.q_proj"},
				{SourceName: "model/lm_head", CanonicalName: "model.lm_head"},
				{SourceName: "model/norm", CanonicalName: "model.norm"},
			},
			skipped: []PyTorchSkippedKey{
				{Key: "_CHECKPOINTABLE_OBJECT_GRAPH", Reason: PyTorchSkippedNonTensorLeaf},
				{Key: "save_counter", Reason: PyTorchSkippedTrainingMetadata},
			},
			required: []string{
				"checkpoint", "model.conversion.json", "model.safetensors",
				"model-1.data-00000-of-00001", "model-1.index",
			},
		},
		{
			name:         "jax flax orbax checkpoint",
			dir:          "jax-checkpoint",
			sourceSubdir: "checkpoint",
			recordID:     "jax:tiny-jax-flax:13a33ef0dfa7",
			framework:    FrameworkJAX,
			runtime:      true,
			tensors: []expectedFrameworkGoldenTensor{
				{name: "dense.bias", shape: []int64{3}, dtype: "float32", payload: "15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b"},
				{name: "dense.kernel", shape: []int64{4, 3}, dtype: "float32", payload: "3d172884c0f67c5c57842735bbb4f97a6d240220e9646d2b469145af1ad93f17"},
				{name: "norm.bias", shape: []int64{3}, dtype: "float32", payload: "15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b"},
				{name: "norm.scale", shape: []int64{3}, dtype: "float32", payload: "8a31a40ecac0ceb4d87b30bd156ca7a547e8e33dc071454b765fbc777d1c34a1"},
				{name: "q_proj.kernel", shape: []int64{2, 2}, dtype: "bfloat16", payload: "7949b791af2228b6f99b087b1322237fdb8dcf2900ca5b97a64f3fb087d0d61a"},
			},
			mappings: []FrameworkNameMapping{
				{SourceName: "params/dense/bias", CanonicalName: "dense.bias"},
				{SourceName: "params/dense/kernel", CanonicalName: "dense.kernel"},
				{SourceName: "params/norm/bias", CanonicalName: "norm.bias"},
				{SourceName: "params/norm/scale", CanonicalName: "norm.scale"},
				{SourceName: "params/q_proj/kernel", CanonicalName: "q_proj.kernel"},
			},
			skipped: []PyTorchSkippedKey{
				{Key: "step", Reason: PyTorchSkippedTrainingMetadata},
			},
			required: []string{
				"checkpoint/_CHECKPOINT_METADATA", "checkpoint/manifest.ocdbt",
				"model.conversion.json", "model.safetensors",
			},
		},
		{
			name:         "mlx safetensors package",
			dir:          "mlx-checkpoint",
			sourceSubdir: ".",
			recordID:     "mlx:tiny-mlx:793e93a24bd8",
			framework:    FrameworkMLX,
			runtime:      false,
			tensors: []expectedFrameworkGoldenTensor{
				{name: "model.embed_tokens.weight", shape: []int64{4, 3}, dtype: "float32", payload: "3d172884c0f67c5c57842735bbb4f97a6d240220e9646d2b469145af1ad93f17"},
				{name: "model.layers.0.self_attn.q_proj.weight", shape: []int64{3, 3}, dtype: "float16", payload: "d210fd96152e7854084cad07b44e9fe6a2b75b25cf6fe99ea2b6db3a9d1596e3"},
				{name: "model.norm.weight", shape: []int64{3}, dtype: "float32", payload: "c23888948d5d7b6e79f08608b60adabeb993db51b3dc234df30b048900281da6"},
				{name: "model.rotary.inv_freq", shape: []int64{2}, dtype: "int64", payload: "0c730b69905c5ef7a4ca5269f72365400bde2dd2c04eaf9bbb3d1c4a265a0131"},
			},
			required: []string{
				"config.json", "model.conversion.json", "model.safetensors",
				"weights.safetensors",
			},
		},
	}
}

// TestT403GoldenFrameworkCheckpointsMatchPinnedValues memverifikasi golden
// fixture ketiga framework tanpa runtime framework apa pun di Go: record
// ketat diparse, seluruh berkas sumber di-hash ulang, keluaran SafeTensors
// dibuka parser GoTorch, dan nilai payload dicocokkan dengan ekspektasi
// terpin. Paritas model tetap gate TASK_43.
func TestT403GoldenFrameworkCheckpointsMatchPinnedValues(t *testing.T) {
	options := DefaultFrameworkConversionVerificationOptions()
	for _, fixture := range goldenFrameworkFixtures() {
		t.Run(fixture.name, func(t *testing.T) {
			dir := filepath.Join("testdata", fixture.dir)
			sourceDir := filepath.Join(dir, fixture.sourceSubdir)
			outputPath := filepath.Join(dir, "model.safetensors")
			recordPath := filepath.Join(dir, "model.conversion.json")

			recordData, err := os.ReadFile(recordPath)
			if err != nil {
				t.Fatalf("read golden record: %v", err)
			}
			record, err := ParseFrameworkConversionRecord(recordData, options.Limits)
			if err != nil {
				t.Fatalf("parse golden record: %v", err)
			}
			if record.RecordID != fixture.recordID {
				t.Fatalf("record_id = %q, want %q", record.RecordID, fixture.recordID)
			}
			if record.Parameters.Framework != fixture.framework || record.Parameters.FrameworkRuntime != fixture.runtime {
				t.Fatalf("framework params = %q/runtime %v, want %q/%v", record.Parameters.Framework, record.Parameters.FrameworkRuntime, fixture.framework, fixture.runtime)
			}
			if !record.Output.Deterministic || len(record.Output.NondeterministicMetadata) != 0 {
				t.Fatalf("golden output must be deterministic without nondeterministic metadata")
			}

			report, err := VerifyFrameworkConversionRecord(*record, sourceDir, outputPath, options)
			if err != nil {
				t.Fatalf("verify golden conversion: %v", err)
			}
			if report.TensorCount != len(fixture.tensors) || report.MappingCount != len(fixture.mappings) || report.SkippedKeyCount != len(fixture.skipped) {
				t.Fatalf("unexpected report counts: %+v", report)
			}

			file, err := ReadSafetensorsFile(outputPath, options.SafetensorsLimits)
			if err != nil {
				t.Fatalf("read golden safetensors: %v", err)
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
				raw, err := file.Bytes(got.Name)
				if err != nil {
					t.Fatalf("read tensor %q payload: %v", got.Name, err)
				}
				if digest := sha256.Sum256(raw); hex.EncodeToString(digest[:]) != want.payload {
					t.Fatalf("tensor %q payload does not match pinned values", got.Name)
				}
			}
			if !slices.Equal(record.NameMappings, fixture.mappings) {
				t.Fatalf("mappings = %+v, want %+v", record.NameMappings, fixture.mappings)
			}
			if !slices.Equal(record.SkippedKeys, fixture.skipped) {
				t.Fatalf("skipped keys = %+v, want %+v", record.SkippedKeys, fixture.skipped)
			}

			encoded, err := MarshalFrameworkConversionRecord(*record, options.Limits)
			if err != nil {
				t.Fatalf("marshal golden record: %v", err)
			}
			reparsed, err := ParseFrameworkConversionRecord(encoded, options.Limits)
			if err != nil {
				t.Fatalf("reparse canonical record: %v", err)
			}
			reencoded, err := MarshalFrameworkConversionRecord(*reparsed, options.Limits)
			if err != nil {
				t.Fatalf("re-marshal canonical record: %v", err)
			}
			if string(encoded) != string(reencoded) {
				t.Fatalf("canonical record is not stable across marshal round trip")
			}
		})
	}
}

// TestT403GoldenFrameworkFixturesArePinnedToTheRepository memastikan berkas
// fixture golden benar-benar ada di pohon repository.
func TestT403GoldenFrameworkFixturesArePinnedToTheRepository(t *testing.T) {
	for _, fixture := range goldenFrameworkFixtures() {
		for _, name := range fixture.required {
			path := filepath.Join("testdata", fixture.dir, filepath.FromSlash(name))
			info, err := os.Stat(path)
			if err != nil || info.IsDir() {
				t.Fatalf("pinned fixture %q missing (stat err: %v)", path, err)
			}
		}
	}
}
