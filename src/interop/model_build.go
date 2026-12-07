package interop

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// ModelBuildOptions mengontrol konstruksi dan pemuatan satu model
// decoder-only dari checkpoint Safetensors.
type ModelBuildOptions struct {
	// DType adalah dtype target model. Invalid berarti Float32; hanya
	// Float32/Float64 yang diterima (modul nn/transformer). Tensor sumber
	// float16/bfloat16/float64 dikonversi secara eksplisit ke dtype ini.
	DType dtype.DType
	// TieWeights bila non-nil memaksa mode tied/untied. Nil berarti:
	// nilai tie_word_embeddings dari config bila dinyatakan, selain itu
	// tied tepat bila checkpoint tidak memuat lm_head.weight.
	TieWeights *bool
	// DescriptorID memilih deskriptor arsitektur; kosong berarti
	// "decoder-only" bawaan.
	DescriptorID string
}

// ModelLoadReport merangkum hasil pemuatan bobot yang berhasil.
type ModelLoadReport struct {
	Architecture      string         `json:"architecture"`
	DescriptorID      string         `json:"descriptor_id"`
	DescriptorVersion int            `json:"descriptor_version"`
	TiedWeights       bool           `json:"tied_weights"`
	LoadedKeys        int            `json:"loaded_keys"`
	ConvertedKeys     int            `json:"converted_keys"`
	TargetDType       string         `json:"target_dtype"`
	SourceDTypes      map[string]int `json:"source_dtypes"`
}

// ModelLoadManifest adalah manifest muatan model hasil build: arsitektur,
// revisi, aset tokenizer, shard bobot, dtype sumber dan target, serta mode
// inferensi yang benar-benar didukung jalur ini. Manifest ini berbeda dari
// ModelCompatibilityManifest (governance fixture): yang ini mencatat
// muatan konkret yang baru saja dibangun dan divalidasi.
type ModelLoadManifest struct {
	Architecture        string   `json:"architecture"`
	GoTorchArchitecture string   `json:"gotorch_architecture"`
	DescriptorID        string   `json:"descriptor_id"`
	DescriptorVersion   int      `json:"descriptor_version"`
	Revision            string   `json:"revision,omitempty"`
	TokenizerAssets     []string `json:"tokenizer_assets,omitempty"`
	// VocabularyDigest adalah identitas kosakata tokenizer yang terikat
	// pada muatan ini ("sha256:<hex>", kosong bila tidak dinyatakan).
	VocabularyDigest string   `json:"vocabulary_digest,omitempty"`
	WeightShards     []string `json:"weight_shards,omitempty"`
	SourceDType      string   `json:"source_dtype"`
	LoadDType        string   `json:"load_dtype"`
	TiedWeights      bool     `json:"tied_weights"`
	InferenceModes   []string `json:"inference_modes"`
	LoadedKeys       int      `json:"loaded_keys"`
	// Checksums memetakan nama berkas bundle ke digest "sha256:<hex>".
	// Bila ada, loader memverifikasi isi berkas sebelum memuat bobot.
	Checksums map[string]string `json:"checksums,omitempty"`
	// Adapter mencatat adapter LoRA yang disertakan dalam bundle, bila ada.
	Adapter *AdapterManifestInfo `json:"adapter,omitempty"`
}

// maxBundleManifestEntries membatasi jumlah entri daftar/map manifest bundle
// agar direktori bundle buatan tidak memaksa pekerjaan tak terbatas di loader.
const maxBundleManifestEntries = 4096

// Validate memeriksa kelengkapan dan keunikan mansifest muatan.
func (m ModelLoadManifest) Validate() error {
	if strings.TrimSpace(m.Architecture) == "" || strings.TrimSpace(m.DescriptorID) == "" || m.DescriptorVersion < 1 {
		return fmt.Errorf("%w: manifest needs architecture and descriptor identity", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.LoadDType) == "" {
		return fmt.Errorf("%w: manifest needs load dtype", errs.ErrInvalidArgument)
	}
	if len(m.InferenceModes) == 0 {
		return fmt.Errorf("%w: manifest needs at least one inference mode", errs.ErrInvalidArgument)
	}
	for _, field := range []struct {
		name   string
		values []string
	}{
		{"tokenizer assets", m.TokenizerAssets},
		{"weight shards", m.WeightShards},
		{"inference modes", m.InferenceModes},
	} {
		if len(field.values) > maxBundleManifestEntries {
			return fmt.Errorf("%w: manifest %s count %d exceeds limit %d", errs.ErrInvalidArgument, field.name, len(field.values), maxBundleManifestEntries)
		}
		seen := make(map[string]struct{}, len(field.values))
		for _, v := range field.values {
			if strings.TrimSpace(v) == "" {
				return fmt.Errorf("%w: manifest %s contains an empty entry", errs.ErrInvalidArgument, field.name)
			}
			if _, dup := seen[v]; dup {
				return fmt.Errorf("%w: manifest %s contains duplicate %q", errs.ErrInvalidArgument, field.name, v)
			}
			seen[v] = struct{}{}
			// Aset tokenizer dan shard bobot adalah nama berkas dalam direktori
			// bundle; entri dengan separator path ditolak di manifest.
			if field.name != "inference modes" {
				if err := validateShardFileName(v); err != nil {
					return err
				}
			}
		}
	}
	if m.LoadedKeys < 0 {
		return fmt.Errorf("%w: manifest loaded keys must not be negative", errs.ErrInvalidArgument)
	}
	if m.VocabularyDigest != "" {
		if err := ValidateVocabularyDigest(m.VocabularyDigest); err != nil {
			return err
		}
	}
	if len(m.Checksums) > maxBundleManifestEntries {
		return fmt.Errorf("%w: manifest checksums count %d exceeds limit %d", errs.ErrInvalidArgument, len(m.Checksums), maxBundleManifestEntries)
	}
	for name, sum := range m.Checksums {
		if err := validateShardFileName(name); err != nil {
			return err
		}
		if !strings.HasPrefix(sum, "sha256:") || len(sum) != len("sha256:")+64 {
			return fmt.Errorf("%w: manifest checksum for %q has invalid format", errs.ErrInvalidArgument, name)
		}
	}
	if m.Adapter != nil {
		if strings.TrimSpace(m.Adapter.File) == "" || strings.TrimSpace(m.Adapter.RootName) == "" || m.Adapter.Rank <= 0 {
			return fmt.Errorf("%w: adapter manifest needs file, root name and positive rank", errs.ErrInvalidArgument)
		}
		if err := validateShardFileName(m.Adapter.File); err != nil {
			return err
		}
	}
	return nil
}

// CheckWeightSourceSupported menolak format bobot di luar Safetensors.
// .pt/.pth/.bin/.pkl dan format tak dikenal ditolak eksplisit; tidak ada
// jalur konversi pickle/arbitrary-object yang diterima.
func CheckWeightSourceSupported(name string) error {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".safetensors":
		return nil
	case ".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt":
		return fmt.Errorf("%w: weight format %q is not supported; safetensors only", errs.ErrUnsupportedOperation, filepath.Ext(name))
	default:
		return fmt.Errorf("%w: unknown weight format for %q; safetensors only", errs.ErrUnsupportedOperation, name)
	}
}

func hfNormToComponent(norm HuggingFaceNorm) string {
	switch norm {
	case HuggingFaceNormRMS:
		return transformer.ComponentNormRMS
	case HuggingFaceNormLayer:
		return transformer.ComponentNormLayer
	default:
		return string(norm)
	}
}

func convertWeightTensor(value *tensor.Tensor, target dtype.DType) (*tensor.Tensor, bool, error) {
	meta, err := value.Metadata()
	if err != nil {
		return nil, false, err
	}
	source := meta.DType()
	if source == target {
		return value, false, nil
	}
	switch target {
	case dtype.Float32:
		switch source {
		case dtype.Float16, dtype.BFloat16:
			converted, err := quantization.ConvertTensorToFloat32(value)
			return converted, err == nil, err
		case dtype.Float64:
			values, err := tensor.Read[float64](value)
			if err != nil {
				return nil, false, err
			}
			converted := make([]float32, len(values))
			for i, v := range values {
				converted[i] = float32(v)
			}
			out, err := tensor.From(converted, meta.Shape().Dims()...)
			return out, err == nil, err
		}
	case dtype.Float64:
		switch source {
		case dtype.Float16, dtype.BFloat16:
			converted, err := quantization.ConvertTensorToFloat64(value)
			return converted, err == nil, err
		case dtype.Float32:
			values, err := tensor.Read[float32](value)
			if err != nil {
				return nil, false, err
			}
			converted := make([]float64, len(values))
			for i, v := range values {
				converted[i] = float64(v)
			}
			out, err := tensor.From(converted, meta.Shape().Dims()...)
			return out, err == nil, err
		}
	}
	return nil, false, fmt.Errorf("%w: cannot convert weight dtype %s to %s", errs.ErrUnsupportedDType, source, target)
}

// BuildAndLoadDecoderOnlyModel membangun model decoder-only dari plan
// HuggingFace yang tervalidasi dan memuat bobot Safetensors dari direktori
// summary sesuai indeks shard. Pemetaan kunci deterministik, cakupan shard
// dan kunci divalidasi ketat (missing/unexpected/unmapped adalah error),
// dtype sumber dikonversi eksplisit ke dtype target model, dan seluruh
// parameter model wajib terisi sebelum model dikembalikan. Pada error
// model tidak dikembalikan.
func BuildAndLoadDecoderOnlyModel(ctx context.Context, plan *HuggingFacePlan, dir string, index *SafetensorsIndex, opts ModelBuildOptions) (*transformer.DecoderOnlyModel, *ModelLoadReport, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if plan == nil || index == nil {
		return nil, nil, fmt.Errorf("%w: plan and safetensors index are required", errs.ErrInvalidArgument)
	}
	if plan.Architecture.GoTorchArch != GoTorchArchTransformerDecoderBlock {
		return nil, nil, fmt.Errorf("%w: architecture %q target %q is not an executable decoder-only model", errs.ErrUnsupportedOperation, plan.Architecture.ModelType, plan.Architecture.GoTorchArch)
	}
	for _, shard := range index.ShardFiles() {
		if err := CheckWeightSourceSupported(shard); err != nil {
			return nil, nil, err
		}
	}
	descriptorID := opts.DescriptorID
	if descriptorID == "" {
		descriptorID = "decoder-only"
	}
	desc, ok := transformer.LookupArchitecture(descriptorID, 0)
	if !ok || desc.Kind != transformer.ArchitectureKindDecoderOnly {
		return nil, nil, fmt.Errorf("%w: architecture descriptor %q is not a registered decoder-only descriptor", errs.ErrUnsupportedOperation, descriptorID)
	}
	if hfNormToComponent(plan.Architecture.Norm) != desc.Norm || string(plan.Architecture.FeedForward) != desc.FeedForward || string(plan.Architecture.Position) != desc.Position {
		return nil, nil, fmt.Errorf("%w: plan components (norm=%s ff=%s pos=%s) do not match descriptor %q (%s/%s/%s)", errs.ErrInvalidArgument,
			plan.Architecture.Norm, plan.Architecture.FeedForward, plan.Architecture.Position, desc.ID, desc.Norm, desc.FeedForward, desc.Position)
	}
	targetDType := opts.DType
	if targetDType == dtype.Invalid {
		targetDType = dtype.Float32
	}
	if targetDType != dtype.Float32 && targetDType != dtype.Float64 {
		return nil, nil, fmt.Errorf("%w: model dtype %v not supported (float32/float64 only)", errs.ErrUnsupportedDType, targetDType)
	}
	hasLMHead := false
	for _, name := range index.WeightNames() {
		if name == "lm_head.weight" {
			hasLMHead = true
			break
		}
	}
	tied := !hasLMHead
	if plan.HasTieWordEmbeddings {
		tied = plan.TieWordEmbeddings
	}
	if opts.TieWeights != nil {
		tied = *opts.TieWeights
	}
	if tied && hasLMHead {
		return nil, nil, fmt.Errorf("%w: checkpoint contains lm_head.weight but tied weights were resolved; load untied or remove the tie", errs.ErrInvalidArgument)
	}
	tiePtr := tied
	cfg := transformer.ModelConfig{
		VocabularySize:  int64(plan.VocabularySize),
		HiddenDim:       int64(plan.ModelDim),
		Layers:          int64(plan.Layers),
		QueryHeads:      int64(plan.QueryHeads),
		KeyValueHeads:   int64(plan.KeyValueHeads),
		IntermediateDim: int64(plan.HiddenDim),
		MaxSeqLen:       int64(plan.MaxPositionEmbeddings),
		RoPETheta:       plan.RoPETheta,
		TieWeights:      &tiePtr,
		DType:           targetDType,
		RNG:             nn.NewRNG(1),
	}
	model, err := transformer.NewDecoderOnlyModel("model", desc, cfg)
	if err != nil {
		return nil, nil, err
	}
	fail := func(err error) (*transformer.DecoderOnlyModel, *ModelLoadReport, error) {
		_ = model.Close()
		return nil, nil, err
	}
	nameMap := model.ParameterNameMap()
	expected := make([]string, 0, len(nameMap))
	for logical := range nameMap {
		if tied && logical == "lm_head.weight" {
			continue
		}
		hfName, ok := HFKeyForLogical(logical)
		if !ok {
			return fail(fmt.Errorf("%w: no Hugging Face key for logical parameter %q", errs.ErrInvalidState, logical))
		}
		expected = append(expected, hfName)
	}
	sort.Strings(expected)
	state, _, err := LoadSafetensorsWeights(ctx, dir, index, SafetensorsLoadOptions{
		Expected: expected,
		Mapper:   NewDecoderOnlyWeightMapper(nameMap),
		Strict:   true,
	}, DefaultSafetensorsLoadLimits())
	if err != nil {
		return fail(err)
	}
	defer state.Close()

	converted := nn.NewStateDict()
	committed := false
	defer func() {
		if !committed {
			_ = converted.Close()
		}
	}()
	report := &ModelLoadReport{
		Architecture:      plan.Architecture.ModelType,
		DescriptorID:      desc.ID,
		DescriptorVersion: desc.Version,
		TiedWeights:       tied,
		TargetDType:       targetDType.String(),
		SourceDTypes:      map[string]int{},
	}
	for _, name := range state.Names() {
		sourceTensor, err := state.Get(name)
		if err != nil {
			return fail(err)
		}
		meta, err := sourceTensor.Metadata()
		if err != nil {
			_ = sourceTensor.Close()
			return fail(err)
		}
		report.SourceDTypes[meta.DType().String()]++
		convertedTensor, wasConverted, err := convertWeightTensor(sourceTensor, targetDType)
		if err != nil {
			_ = sourceTensor.Close()
			return fail(fmt.Errorf("weight %q: %w", name, err))
		}
		if wasConverted {
			report.ConvertedKeys++
		}
		putErr := converted.Put(name, convertedTensor)
		_ = convertedTensor.Close()
		_ = sourceTensor.Close()
		if putErr != nil {
			return fail(putErr)
		}
	}
	if err := nn.LoadStateDict(model, converted); err != nil {
		return fail(err)
	}
	// Kelengkapan akhir: setiap parameter model harus punya entri termuat.
	loaded := make(map[string]struct{}, len(converted.Names()))
	for _, name := range converted.Names() {
		loaded[name] = struct{}{}
	}
	for _, named := range model.Parameters() {
		if _, ok := loaded[named.Name]; !ok {
			return fail(fmt.Errorf("%w: model parameter %q was not loaded", errs.ErrInvalidArgument, named.Name))
		}
	}
	report.LoadedKeys = len(converted.Names())
	committed = true
	return model, report, nil
}

// ModelManifestFor membangun manifest muatan untuk model yang baru
// dibangun dan dimuat. InferenceModes yang diklaim hanya yang benar-benar
// tersedia pada jalur ini: forward langsung pada model. Daftar shard dan
// aset tokenizer disalin terurut.
func ModelManifestFor(plan *HuggingFacePlan, report *ModelLoadReport, revision string, tokenizerAssets, weightShards []string, vocabularyDigest string) ModelLoadManifest {
	if plan == nil || report == nil {
		return ModelLoadManifest{}
	}
	assets := append([]string(nil), tokenizerAssets...)
	sort.Strings(assets)
	shards := append([]string(nil), weightShards...)
	sort.Strings(shards)
	return ModelLoadManifest{
		Architecture:        plan.Architecture.ModelType,
		GoTorchArchitecture: plan.Architecture.GoTorchArch,
		DescriptorID:        report.DescriptorID,
		DescriptorVersion:   report.DescriptorVersion,
		Revision:            revision,
		TokenizerAssets:     assets,
		VocabularyDigest:    vocabularyDigest,
		WeightShards:        shards,
		SourceDType:         plan.DType.String(),
		LoadDType:           report.TargetDType,
		TiedWeights:         report.TiedWeights,
		InferenceModes:      []string{"forward"},
		LoadedKeys:          report.LoadedKeys,
	}
}
