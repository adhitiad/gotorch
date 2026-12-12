package interop

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT117ReferenceFixturesPinVersionsAndTolerances mengunci versi referensi
// PyTorch dan versi kontrak schema agar perubahan apa pun disengaja.
func TestT117ReferenceFixturesPinVersionsAndTolerances(t *testing.T) {
	if len(pinnedPyTorchForwards) == 0 || len(pinnedPyTorchGradients) == 0 {
		t.Fatal("pinned PyTorch forward/gradient fixtures are empty")
	}
	for _, ref := range pinnedPyTorchForwards {
		if ref.TorchVersion != "2.4.0" {
			t.Fatalf("forward fixture %q pins PyTorch %q, want 2.4.0", ref.Operator, ref.TorchVersion)
		}
		if ref.AbsTol <= 0 || ref.RelTol <= 0 {
			t.Fatalf("forward fixture %q has non-positive tolerance", ref.Operator)
		}
	}
	for _, ref := range pinnedPyTorchGradients {
		if ref.TorchVersion != "2.4.0" {
			t.Fatalf("gradient fixture %q pins PyTorch %q, want 2.4.0", ref.Operator, ref.TorchVersion)
		}
		if ref.AbsTol <= 0 || ref.RelTol <= 0 {
			t.Fatalf("gradient fixture %q has non-positive tolerance", ref.Operator)
		}
	}

	versions := map[string]uint32{
		"compatibility matrix":  CompatibilityMatrixVersion,
		"manifest":              ManifestVersion,
		"hugging face metadata": HuggingFaceMetadataVersion,
		"safetensors index":     SafetensorsIndexVersion,
		"pytorch conversion":    PyTorchConversionContractVersion,
		"pytorch training":      PyTorchTrainingContractVersion,
		"pytorch boundary":      PyTorchBoundaryContractVersion,
		"pytorch semantics":     PyTorchSemanticsVersion,
	}
	wantVersions := map[string]uint32{
		"compatibility matrix":  2,
		"manifest":              2,
		"hugging face metadata": 1,
		"safetensors index":     1,
		"pytorch conversion":    1,
		"pytorch training":      1,
		"pytorch boundary":      1,
		"pytorch semantics":     1,
	}
	for name, got := range versions {
		if got != wantVersions[name] {
			t.Fatalf("%s version = %d, want %d (update fixtures and docs deliberately)", name, got, wantVersions[name])
		}
	}

	// 9 sejak TASK_36 T36.1 menambahkan Q6_K sebagai tipe terdekode
	// tambahan yang dipilih secara eksplisit (subset awal semula 8);
	// 10 sejak TASK_39 T39.1 menambahkan BF16 sebagai tipe GGML
	// distinct terdekode (storage decoding saja, bukan target compute).
	if got := len(GGMLTypes()); got != 10 {
		t.Fatalf("registered GGML types = %d, want 10 (initial subset + Q6_K + BF16)", got)
	}

	nativeFile, err := ParseNative(goldenNativeBytes(t), DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ParseNative golden: %v", err)
	}
	if nativeFile.Version != 1 {
		t.Fatalf("native container version = %d, want 1", nativeFile.Version)
	}
}

// TestT117ReferenceModelFixtureDeterministicForward menjalankan fixture model
// referensi (config, bobot sintetis deterministik, token input terpin) dua
// kali dan melalui bundle export/load, dengan toleransi eksplisit.
func TestT117ReferenceModelFixtureDeterministicForward(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	tokens := []int64{1, 4, 2, 7}

	build := func() ([]float32, *ModelLoadReport) {
		model, report, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
		if err != nil {
			t.Fatalf("BuildAndLoadDecoderOnlyModel: %v", err)
		}
		defer model.Close()
		return forwardDecoderOnly(t, model, tokens), report
	}

	first, report := build()
	if report.Architecture != "llama" || report.LoadedKeys == 0 {
		t.Fatalf("reference model report = %+v", report)
	}
	if len(first) != 44 { // [seq=4, vocab=11]
		t.Fatalf("reference forward length = %d, want 44", len(first))
	}
	for i, value := range first {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("reference forward value[%d] is not finite: %v", i, value)
		}
	}

	second, _ := build()
	assertCloseSlice(t, toFloat64Slice(first), toFloat64Slice(second), 1e-5, 1e-5, "deterministic reference forward")

	// Bundle round trip: bobot yang sama harus merekonstruksi forward yang sama.
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad for bundle: %v", err)
	}
	defer model.Close()
	bundleDir := filepath.Join(t.TempDir(), "bundle")
	if _, err := ExportDecoderOnlyModel(plan, model, bundleDir, ExportOptions{}); err != nil {
		t.Fatalf("ExportDecoderOnlyModel: %v", err)
	}
	loaded, loadedAdapter, _, err := LoadModelBundle(ctx, bundleDir, nil)
	if err != nil {
		t.Fatalf("LoadModelBundle: %v", err)
	}
	defer loaded.Close()
	if loadedAdapter != nil {
		loadedAdapter.Close()
		t.Fatal("weights-only bundle unexpectedly returned an adapter")
	}
	bundled := forwardDecoderOnly(t, loaded, tokens)
	assertCloseSlice(t, toFloat64Slice(bundled), toFloat64Slice(first), 1e-5, 1e-5, "bundle round-trip forward")
}

func toFloat64Slice(in []float32) []float64 {
	out := make([]float64, len(in))
	for i, value := range in {
		out[i] = float64(value)
	}
	return out
}

// TestT117SafetensorsRoundTripAndCorruption adalah bagian Safetensors dari
// suite regresi format.
func TestT117SafetensorsRoundTripAndCorruption(t *testing.T) {
	data := goldenSafetensorsBytes(t)
	file, err := ParseSafetensors(data, DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ParseSafetensors golden: %v", err)
	}
	if names := file.Names(); len(names) != 1 || names[0] != "w" {
		t.Fatalf("safetensors names = %v", names)
	}
	if _, err := ParseSafetensors(data[:len(data)-1], DefaultSafetensorsLimits()); err == nil {
		t.Fatal("truncated Safetensors payload was accepted")
	}
	corrupt := append([]byte(nil), data...)
	corrupt[10] ^= 0xff // inside the JSON header
	if _, err := ParseSafetensors(corrupt, DefaultSafetensorsLimits()); err == nil {
		t.Fatal("corrupted Safetensors header was accepted")
	}
}

func TestT117NativeRoundTripAndCorruption(t *testing.T) {
	data := goldenNativeBytes(t)
	file, err := ParseNative(data, DefaultNativeLimits())
	if err != nil {
		t.Fatalf("ParseNative golden: %v", err)
	}
	if err := file.Verify(); err != nil {
		t.Fatalf("golden native Verify: %v", err)
	}
	corrupt := append([]byte(nil), data...)
	corrupt[len(corrupt)-1] ^= 0xff
	if _, err := ParseNative(corrupt, DefaultNativeLimits()); err == nil {
		t.Fatal("digest-corrupt native payload was accepted")
	}
}

func TestT117ONNXRoundTripAndCorruption(t *testing.T) {
	model, err := ParseONNX(simpleONNXModel(), DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX simple: %v", err)
	}
	defer model.Close()
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX round trip: %v", err)
	}
	reparsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX round trip: %v", err)
	}
	defer reparsed.Close()
	if len(reparsed.Nodes) != 1 || reparsed.Nodes[0].OpType != "Add" {
		t.Fatalf("round-tripped ONNX nodes = %+v", reparsed.Nodes)
	}
	trailing := append(simpleONNXModel(), 0x00)
	if _, err := ParseONNX(trailing, DefaultONNXLimits()); err == nil {
		t.Fatal("ONNX model with trailing bytes was accepted")
	}
}

// TestT117CPUBackendParityAgainstReference menjalankan operasi yang sama
// melalui registry CPU default dan backend referensi Pure Go.
func TestT117CPUBackendParityAgainstReference(t *testing.T) {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()
	if len(registry.Backends()) == 0 {
		t.Fatal("default CPU registry has no backends")
	}
	reference := compute.NewReferenceCPUBackend()
	ctx := context.Background()

	cases := []struct {
		name string
		op   string
		dims []int64
		a, b []float32
		want []float32
	}{
		{name: "add", op: compute.OpAdd, dims: []int64{4}, a: []float32{1, 2, 3, 4}, b: []float32{2, 3, 4, 5}, want: []float32{3, 5, 7, 9}},
		{name: "matmul", op: compute.OpMatMul, dims: []int64{2, 2}, a: []float32{1, 2, 3, 4}, b: []float32{5, 6, 7, 8}, want: []float32{19, 22, 43, 50}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(useRegistry bool) []float32 {
				aTensor, aArg := regressionTensorArg(t, tc.a, tc.dims...)
				defer aTensor.Close()
				bTensor, bArg := regressionTensorArg(t, tc.b, tc.dims...)
				defer bTensor.Close()
				outTensor, outArg := regressionTensorArg(t, make([]float32, len(tc.want)), tc.dims...)
				defer outTensor.Close()
				spec := compute.KernelSpec{Operation: tc.op, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
				invocation := compute.Invocation{
					Inputs:  []compute.Argument{aArg, bArg},
					Outputs: []compute.Argument{outArg},
				}
				if useRegistry {
					if err := registry.Execute(ctx, spec, invocation); err != nil {
						t.Fatalf("registry Execute(%s): %v", tc.op, err)
					}
				} else if err := compute.Run(ctx, reference, spec, invocation); err != nil {
					t.Fatalf("reference Run(%s): %v", tc.op, err)
				}
				values, err := tensor.Read[float32](outTensor)
				if err != nil {
					t.Fatalf("tensor.Read output: %v", err)
				}
				return values
			}

			registryValues := run(true)
			referenceValues := run(false)
			assertCloseSlice(t, toFloat64Slice(registryValues), toFloat64Slice(tc.want), 1e-6, 1e-6, tc.name+" registry vs fixture")
			assertCloseSlice(t, toFloat64Slice(referenceValues), toFloat64Slice(tc.want), 1e-6, 1e-6, tc.name+" reference vs fixture")
			assertCloseSlice(t, toFloat64Slice(registryValues), toFloat64Slice(referenceValues), 1e-6, 1e-6, tc.name+" registry vs reference")
		})
	}
}

func regressionTensorArg(t *testing.T, values []float32, dims ...int64) (*tensor.Tensor, compute.Argument) {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	metadata, err := value.Metadata()
	if err != nil {
		t.Fatalf("tensor.Metadata: %v", err)
	}
	storageHandle, offset, err := value.Storage()
	if err != nil {
		t.Fatalf("tensor.Storage: %v", err)
	}
	return value, compute.Argument{Metadata: metadata, Storage: storageHandle, Offset: offset}
}

// TestT117SchemaUpgradeBoundaries mem-pin perilaku lintas versi schema:
// versi yang didukung diterima, versi di luar rentang ditolak.
func TestT117SchemaUpgradeBoundaries(t *testing.T) {
	if _, err := ParseModelCompatibilityManifest([]byte(validManifestJSON), DefaultManifestLimits()); err != nil {
		t.Fatalf("manifest v2 should parse: %v", err)
	}
	for _, version := range []string{"1", "3", "999"} {
		v := strings.Replace(validManifestJSON, `"manifest_version": 2`, `"manifest_version": `+version, 1)
		if _, err := ParseModelCompatibilityManifest([]byte(v), DefaultManifestLimits()); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
			t.Fatalf("manifest version %s error = %v, want ErrUnsupportedSerializationVersion", version, err)
		}
	}

	nativeData := goldenNativeBytes(t)
	binary.LittleEndian.PutUint32(nativeData[nativeMagicBytes:nativeMagicBytes+4], 2)
	if _, err := ParseNative(nativeData, DefaultNativeLimits()); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
		t.Fatalf("native container v2 error = %v, want ErrUnsupportedSerializationVersion", err)
	}

	if _, err := ParseSafetensorsIndex([]byte(shardedIndexJSON), DefaultSafetensorsIndexLimits()); err != nil {
		t.Fatalf("safetensors index v1 should parse: %v", err)
	}
	withExtra := strings.Replace(shardedIndexJSON, "{", "{\"extra_field\": 1,", 1)
	if _, err := ParseSafetensorsIndex([]byte(withExtra), DefaultSafetensorsIndexLimits()); err == nil {
		t.Fatal("safetensors index with unknown field was accepted")
	}

	if _, err := ParseHuggingFaceConfig([]byte(validHuggingFaceConfigJSON), DefaultHuggingFaceLimits()); err != nil {
		t.Fatalf("HF config llama should parse: %v", err)
	}
	bertJSON := strings.Replace(validHuggingFaceConfigJSON, `"model_type": "llama"`, `"model_type": "bert"`, 1)
	if _, err := ParseHuggingFaceConfig([]byte(bertJSON), DefaultHuggingFaceLimits()); err == nil {
		t.Fatal("planned bert HF config was accepted")
	}
}

// TestT117PublishedUnsupportedListsMatchRegistries memastikan daftar
// unsupported yang diterbitkan tetap selaras dengan registry source of truth.
func TestT117PublishedUnsupportedListsMatchRegistries(t *testing.T) {
	for _, op := range []string{"If", "Loop", "Scan", "QuantizeLinear", "StringNormalizer"} {
		if err := ValidateOperator(op, 13, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("ONNX operator %q error = %v, want ErrUnsupportedOperation", op, err)
		}
	}
	for _, tc := range []struct {
		format Format
		name   string
	}{
		{FormatONNX, "FLOAT8E4M3FN"},
		{FormatONNX, "COMPLEX64"},
		{FormatSafetensors, "F8_E4M3"},
		{FormatHuggingFace, "auto"},
	} {
		if err := ValidateDType(tc.format, tc.name); !errors.Is(err, errs.ErrUnsupportedDType) {
			t.Fatalf("dtype %s/%s error = %v, want ErrUnsupportedDType", tc.format, tc.name, err)
		}
	}
	for _, tc := range []struct {
		modelType string
		class     string
	}{
		{"bert", "BertModel"},
		{"gpt2", "GPT2LMHeadModel"},
		{"unknown-model", "UnknownModel"},
	} {
		if _, err := ValidateHuggingFaceArchitecture(tc.modelType, tc.class, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("architecture %s error = %v, want ErrUnsupportedOperation", tc.modelType, err)
		}
	}
	if err := PTRejectOperator("torch.cond (control flow)"); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("rejected PyTorch op error = %v, want ErrUnsupportedOperation", err)
	}

	// Dokumen publik harus tetap menerbitkan daftar yang sama.
	pkgDir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	docBytes, err := os.ReadFile(filepath.Join(pkgDir, "..", "..", "docs", "public", "guides", "MODEL_INTEROP.md"))
	if err != nil {
		t.Fatalf("read published interop guide: %v", err)
	}
	doc := string(docBytes)
	for _, want := range []string{"bert", "gpt2", "FLOAT8E4M3FN", "torch.compile", "torch.distributed", "one-cycle", "Migrating PyTorch operations", "channels_last", "count_include_pad", "in-place"} {
		if !strings.Contains(doc, want) {
			t.Fatalf("published MODEL_INTEROP.md is missing unsupported-list entry %q", want)
		}
	}
}
