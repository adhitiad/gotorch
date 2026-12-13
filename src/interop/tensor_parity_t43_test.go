package interop

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func t43CorpusLocator(t *testing.T, corpus FixtureCorpus, id string) ArtifactLocator {
	t.Helper()
	record := fixtureCorpusRecordByID(t, corpus, id)
	full := filepath.Join(fixtureCorpusRepoRoot(t), filepath.FromSlash(record.Entry))
	return ArtifactLocator{Path: full, FormatOverride: fixtureCorpusFormatOverride(record.Format)}
}

func t43ReadCorpusTensor(t *testing.T, registry *ArtifactAdapterRegistry, recordID, tensorName string) *tensor.Tensor {
	t.Helper()
	corpus := InteropFixtureCorpus()
	locator := t43CorpusLocator(t, corpus, recordID)
	handle, err := OpenArtifact(context.Background(), registry, locator, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("OpenArtifact(%s): %v", recordID, err)
	}
	defer handle.Close()
	storage, ok := handle.(StorageArtifactHandle)
	if !ok {
		t.Fatalf("handle %s bukan StorageArtifactHandle", recordID)
	}
	value, err := storage.ReadTensor(context.Background(), tensorName)
	if err != nil {
		t.Fatalf("ReadTensor(%s,%q): %v", recordID, tensorName, err)
	}
	return value
}

func t43ReadCorpusONNXInitializer(t *testing.T, registry *ArtifactAdapterRegistry, recordID, name string) *tensor.Tensor {
	t.Helper()
	corpus := InteropFixtureCorpus()
	locator := t43CorpusLocator(t, corpus, recordID)
	handle, err := OpenArtifact(context.Background(), registry, locator, DefaultArtifactContractLimits())
	if err != nil {
		t.Fatalf("OpenArtifact(%s): %v", recordID, err)
	}
	defer handle.Close()
	graph, ok := handle.(GraphArtifactHandle)
	if !ok {
		t.Fatalf("handle %s bukan GraphArtifactHandle", recordID)
	}
	model, err := graph.ReadGraph(context.Background())
	if err != nil {
		t.Fatalf("ReadGraph(%s): %v", recordID, err)
	}
	defer model.Close()
	value, err := model.Initializer(name)
	if err != nil {
		t.Fatalf("Initializer(%s,%q): %v", recordID, name, err)
	}
	return value
}

// TestT43CorpusTensorParity memverifikasi paritas kunci/nama/bentuk/dtype/
// nilai setiap tensor fixture valid korpus terhadap ekspektasi yang
// diturunkan dari builder deterministik T43.1, termasuk urutan Fortran NPY.
func TestT43CorpusTensorParity(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		recordID   string
		tensorName string
		dtypeToken string
		shape      []int64
		values     []float64
	}{
		{"safetensors/single-f32", "a.weight", "float32", []int64{2, 2}, []float64{1, 2, 3, 4}},
		{"safetensors/single-f32", "b.weight", "float16", []int64{2}, []float64{5, 6}},
		{"gguf/tiny-v3", "weight", "float32", []int64{2, 2}, []float64{1, 2, 3, 4}},
		{"native/tiny-state", "weight", "float32", []int64{3}, []float64{1.5, -2, 3}},
		{"npy/tiny-f32-v1", "tiny-f32-v1", "float32", []int64{2}, []float64{1, 2}},
		{"npy/tiny-f64-v2", "tiny-f64-v2", "float64", []int64{2}, []float64{1.5, -2}},
		{"npy/fortran-f32", "fortran-f32", "float32", []int64{2, 2}, []float64{1, 3, 2, 4}},
		{"npz/tiny-two-arrays", "a.weight", "float32", []int64{2}, []float64{1, 2}},
		{"npz/tiny-two-arrays", "b.weight", "int32", []int64{1}, []float64{42}},
		{"raw/tiny", "a.weight", "float32", []int64{2}, []float64{1, 2}},
		{"raw/tiny", "b.weight", "float32", []int64{3}, []float64{3, 4, 5}},
	}
	corpus := InteropFixtureCorpus()
	ctx := context.Background()
	limits := DefaultArtifactContractLimits()
	for _, tc := range cases {
		tc := tc
		t.Run(tc.recordID+"/"+tc.tensorName, func(t *testing.T) {
			locator := t43CorpusLocator(t, corpus, tc.recordID)
			insp, err := InspectArtifact(ctx, registry, locator, limits)
			if err != nil {
				t.Fatalf("InspectArtifact: %v", err)
			}
			if insp.TensorManifest != nil {
				found := false
				for _, ct := range insp.TensorManifest.Tensors {
					if ct.Name == tc.tensorName {
						found = true
						if ct.DType != tc.dtypeToken {
							t.Fatalf("manifest dtype %q, want %q", ct.DType, tc.dtypeToken)
						}
						if !slices.Equal(ct.Shape, tc.shape) {
							t.Fatalf("manifest shape %v, want %v", ct.Shape, tc.shape)
						}
					}
				}
				if !found {
					t.Fatalf("manifest korpus kehilangan tensor %q", tc.tensorName)
				}
			}
			value := t43ReadCorpusTensor(t, registry, tc.recordID, tc.tensorName)
			defer value.Close()
			t43RequireTensorValues(t, value, tc.dtypeToken, tc.shape, tc.values, 0, 0)
		})
	}
}

// TestT43CrossFormatLogicalParity membuktikan nilai logis yang sama
// ([2,2] float32 {1,2,3,4}) terbaca identik dari SafeTensors, GGUF, dan
// initializer ONNX korpus.
func TestT43CrossFormatLogicalParity(t *testing.T) {
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 2, 3, 4}
	safetensorsValue := t43ReadCorpusTensor(t, registry, "safetensors/single-f32", "a.weight")
	defer safetensorsValue.Close()
	ggufValue := t43ReadCorpusTensor(t, registry, "gguf/tiny-v3", "weight")
	defer ggufValue.Close()
	onnxValue := t43ReadCorpusONNXInitializer(t, registry, "onnx/tiny-add", "w")
	defer onnxValue.Close()
	for name, value := range map[string]*tensor.Tensor{
		"safetensors": safetensorsValue,
		"gguf":        ggufValue,
		"onnx":        onnxValue,
	} {
		t.Run(name, func(t *testing.T) {
			t43RequireTensorValues(t, value, "float32", []int64{2, 2}, want, 0, 0)
		})
	}
	if !slices.Equal(t43NumericValues(t, safetensorsValue), t43NumericValues(t, ggufValue)) {
		t.Fatal("nilai logis SafeTensors dan GGUF berbeda")
	}
}

type t43ConversionTensor struct {
	Name     string  `json:"name"`
	Shape    []int64 `json:"shape"`
	DType    string  `json:"dtype"`
	ByteSize int64   `json:"byte_size"`
}

type t43ConversionRecord struct {
	TensorManifest struct {
		Tensors []t43ConversionTensor `json:"tensors"`
	} `json:"tensor_manifest"`
	Aliases []struct {
		AliasID string   `json:"alias_id"`
		Tensors []string `json:"tensors"`
	} `json:"aliases"`
}

// TestT43MigrationManifestParity mencocokkan manifest tensor kanonik hasil
// inspeksi adapter untuk setiap checkpoint migrasi korpus terhadap record
// konversi TASK_40 yang terpin (nama/bentuk/dtype/ukuran payload), membaca
// setiap tensor, dan memverifikasi perilaku tied-weight: setiap grup alias
// record konversi harus berisi tensor-tensor dengan bentuk, dtype, dan byte
// payload identik.
func TestT43MigrationManifestParity(t *testing.T) {
	root := fixtureCorpusRepoRoot(t)
	corpus := InteropFixtureCorpus()
	registry, err := NewDefaultArtifactAdapterRegistry()
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	limits := DefaultArtifactContractLimits()
	for _, record := range corpus.Fixtures {
		if !strings.HasPrefix(record.ID, "migrations/") {
			continue
		}
		record := record
		t.Run(record.ID, func(t *testing.T) {
			var conversionPath string
			for _, file := range record.Files {
				if strings.HasSuffix(file.Path, ".conversion.json") {
					if conversionPath != "" {
						t.Fatalf("record %s punya lebih dari satu berkas .conversion.json", record.ID)
					}
					conversionPath = filepath.Join(root, filepath.FromSlash(file.Path))
				}
			}
			if conversionPath == "" {
				t.Fatalf("record %s tidak mempin berkas konversi", record.ID)
			}
			data, err := os.ReadFile(conversionPath)
			if err != nil {
				t.Fatalf("read conversion record: %v", err)
			}
			var conv t43ConversionRecord
			if err := json.Unmarshal(data, &conv); err != nil {
				t.Fatalf("parse conversion record: %v", err)
			}
			if len(conv.TensorManifest.Tensors) == 0 {
				t.Fatal("conversion record tanpa tensor")
			}
			locator := t43CorpusLocator(t, corpus, record.ID)
			insp, err := InspectArtifact(ctx, registry, locator, limits)
			if err != nil {
				t.Fatalf("InspectArtifact(%s): %v", record.ID, err)
			}
			if insp.TensorManifest == nil {
				t.Fatalf("inspeksi %s tanpa TensorManifest", record.ID)
			}
			adapterByName := make(map[string]CanonicalTensor, len(insp.TensorManifest.Tensors))
			for _, ct := range insp.TensorManifest.Tensors {
				adapterByName[ct.Name] = ct
			}
			if len(adapterByName) != len(conv.TensorManifest.Tensors) {
				t.Fatalf("adapter manifest %d tensor, record konversi %d", len(adapterByName), len(conv.TensorManifest.Tensors))
			}
			handle, err := OpenArtifact(ctx, registry, locator, limits)
			if err != nil {
				t.Fatalf("OpenArtifact(%s): %v", record.ID, err)
			}
			defer handle.Close()
			storage, ok := handle.(StorageArtifactHandle)
			if !ok {
				t.Fatalf("handle %s bukan StorageArtifactHandle", record.ID)
			}
			payloads := make(map[string][]byte)
			for _, want := range conv.TensorManifest.Tensors {
				got, present := adapterByName[want.Name]
				if !present {
					t.Fatalf("manifest adapter kehilangan tensor %q", want.Name)
				}
				if got.DType != want.DType || !slices.Equal(got.Shape, want.Shape) || got.ByteSize != want.ByteSize {
					t.Fatalf("tensor %q adapter %+v tidak cocok record nama/bentuk/dtype/ukuran %+v", want.Name, got, want)
				}
				value, err := storage.ReadTensor(ctx, want.Name)
				if err != nil {
					t.Fatalf("ReadTensor(%q): %v", want.Name, err)
				}
				meta, err := value.Metadata()
				if err != nil {
					value.Close()
					t.Fatal(err)
				}
				if meta.DType().String() != want.DType || !slices.Equal(meta.Shape().Dims(), want.Shape) {
					value.Close()
					t.Fatalf("tensor terbaca %q metadata %s %v, want %s %v", want.Name, meta.DType(), meta.Shape().Dims(), want.DType, want.Shape)
				}
				raw, err := encodeSafetensorsTensor(value, meta.DType())
				value.Close()
				if err != nil {
					t.Fatalf("encode tensor %q: %v", want.Name, err)
				}
				if int64(len(raw)) != want.ByteSize {
					t.Fatalf("tensor %q payload %d byte, record %d", want.Name, len(raw), want.ByteSize)
				}
				payloads[want.Name] = raw
			}
			for _, alias := range conv.Aliases {
				if len(alias.Tensors) < 2 {
					t.Fatalf("grup alias %q berisi %d tensor", alias.AliasID, len(alias.Tensors))
				}
				first := payloads[alias.Tensors[0]]
				for _, name := range alias.Tensors[1:] {
					if !slices.Equal(payloads[name], first) {
						t.Fatalf("tied-weight grup %q: payload %q berbeda dari %q", alias.AliasID, name, alias.Tensors[0])
					}
				}
			}
		})
	}
}
