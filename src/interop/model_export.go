package interop

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Nama berkas baku dalam satu bundle model.
const (
	ModelBundleWeightsFile    = "model.safetensors"
	ModelBundleConfigFile     = "config.json"
	ModelBundleGenerationFile = "generation_config.json"
	ModelBundleAdapterFile    = "adapter.state"
	ModelBundleManifestFile   = "model-manifest.json"
)

// AdapterManifestInfo mencatat adapter LoRA yang disertakan dalam bundle.
type AdapterManifestInfo struct {
	File     string  `json:"file"`
	RootName string  `json:"root_name"`
	Rank     int64   `json:"rank"`
	Alpha    float64 `json:"alpha"`
}

// ExportOptions mengontrol penulisan bundle model.
type ExportOptions struct {
	Revision         string
	TokenizerFiles   []string // path berkas aset tokenizer untuk disalin (basename dikenal)
	VocabularyDigest string   // opsional; divalidasi bentuknya
	Adapter          *peft.Adapter
}

// knownTokenizerAssetFiles adalah nama berkas aset tokenizer yang boleh
// disalin ke dalam bundle.
var knownTokenizerAssetFiles = map[string]bool{
	"vocab.json": true, "vocab.txt": true, "merges.txt": true,
	"added_tokens.json": true, "special_tokens_map.json": true, "tokenizer_config.json": true,
}

const maxBundleFileBytes int64 = 32 << 20

func readBoundedFile(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("%w: file %q exceeds %d bytes", errs.ErrInvalidArgument, path, maxBytes)
	}
	return data, nil
}

func exportConfigJSON(plan *HuggingFacePlan, exportDType dtype.DType) ([]byte, error) {
	hiddenAct := "gelu"
	switch plan.Architecture.FeedForward {
	case HuggingFaceFeedForwardSwiGLU:
		hiddenAct = "silu"
	case HuggingFaceFeedForwardGELUTanh:
		hiddenAct = "gelu_new"
	}
	cfg := map[string]any{
		"model_type":              plan.Architecture.ModelType,
		"architectures":           []string{plan.Architecture.HFClasses[0]},
		"torch_dtype":             exportDType.String(),
		"vocab_size":              int64(plan.VocabularySize),
		"hidden_size":             int64(plan.ModelDim),
		"intermediate_size":       int64(plan.HiddenDim),
		"num_hidden_layers":       int64(plan.Layers),
		"num_attention_heads":     int64(plan.QueryHeads),
		"max_position_embeddings": int64(plan.MaxPositionEmbeddings),
		"hidden_act":              hiddenAct,
	}
	if plan.KeyValueHeads != plan.QueryHeads {
		cfg["num_key_value_heads"] = int64(plan.KeyValueHeads)
	}
	if plan.Architecture.Position == HuggingFacePositionRoPE {
		theta := plan.RoPETheta
		if theta == 0 {
			theta = huggingFaceDefaultRoPETheta
		}
		cfg["rope_theta"] = theta
	}
	if plan.Architecture.Norm == HuggingFaceNormRMS {
		cfg["rms_norm_eps"] = 1e-6
	}
	if plan.HasTieWordEmbeddings {
		cfg["tie_word_embeddings"] = plan.TieWordEmbeddings
	}
	if len(plan.BOS) == 1 {
		cfg["bos_token_id"] = plan.BOS[0]
	} else if len(plan.BOS) > 1 {
		cfg["bos_token_id"] = plan.BOS
	}
	if len(plan.EOS) == 1 {
		cfg["eos_token_id"] = plan.EOS[0]
	} else if len(plan.EOS) > 1 {
		cfg["eos_token_id"] = plan.EOS
	}
	if len(plan.PAD) == 1 {
		cfg["pad_token_id"] = plan.PAD[0]
	} else if len(plan.PAD) > 1 {
		cfg["pad_token_id"] = plan.PAD
	}
	return json.MarshalIndent(cfg, "", "  ")
}

func exportGenerationJSON(plan *HuggingFacePlan) ([]byte, error) {
	cfg := map[string]any{
		"do_sample": plan.DoSample,
	}
	if len(plan.BOS) > 0 {
		cfg["bos_token_id"] = plan.BOS
	}
	if len(plan.EOS) > 0 {
		cfg["eos_token_id"] = plan.EOS
	}
	if plan.SamplingConfig.Temperature > 0 && plan.SamplingConfig.Temperature != 1.0 {
		cfg["temperature"] = plan.SamplingConfig.Temperature
	}
	if plan.SamplingConfig.TopK > 0 {
		cfg["top_k"] = plan.SamplingConfig.TopK
	}
	if plan.SamplingConfig.TopP > 0 && plan.SamplingConfig.TopP < 1.0 {
		cfg["top_p"] = plan.SamplingConfig.TopP
	}
	if plan.SamplingConfig.RepetitionPenalty > 1.0 {
		cfg["repetition_penalty"] = plan.SamplingConfig.RepetitionPenalty
	}
	if plan.MaxNewTokens > 0 {
		cfg["max_new_tokens"] = plan.MaxNewTokens
	}
	return json.MarshalIndent(cfg, "", "  ")
}

// ExportDecoderOnlyModel menulis bundle model yang dapat dimuat ulang:
// config.json, generation_config.json, model.safetensors (bobot base
// dalam nama kunci HF), berkas tokenizer yang diminta, adapter.state
// bila adapter diberikan, dan model-manifest.json. Model terkuantisasi
// (proyektor QuantizedLinear) ditolak karena ekspor menuluskan bobot
// padat. Direktori tujuan dibuat bila belum ada.
func ExportDecoderOnlyModel(plan *HuggingFacePlan, model *transformer.DecoderOnlyModel, dir string, opts ExportOptions) (*ModelLoadManifest, error) {
	if plan == nil || model == nil || model.ModuleBase == nil {
		return nil, fmt.Errorf("%w: plan and model are required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(dir) == "" {
		return nil, fmt.Errorf("%w: empty export directory", errs.ErrInvalidArgument)
	}
	if opts.VocabularyDigest != "" {
		if err := ValidateVocabularyDigest(opts.VocabularyDigest); err != nil {
			return nil, err
		}
	}
	// Tolak proyektor terkuantisasi: ekspor menulis bobot padat.
	for _, block := range model.Blocks {
		for _, p := range []transformer.Projector{block.Attention.Query, block.Attention.Key, block.Attention.Value, block.Attention.Output} {
			if _, quantized := p.(*transformer.QuantizedLinear); quantized {
				return nil, fmt.Errorf("%w: quantized projectors are not exported as dense weights", errs.ErrUnsupportedOperation)
			}
		}
	}
	state, err := nn.StateDictOf(model)
	if err != nil {
		return nil, err
	}
	defer state.Close()
	nameMap := model.ParameterNameMap()
	inverse := make(map[string]string, len(nameMap))
	for logical, actual := range nameMap {
		inverse[actual] = logical
	}
	if len(plan.Architecture.HFClasses) == 0 {
		return nil, fmt.Errorf("%w: plan architecture has no Hugging Face class for export", errs.ErrInvalidArgument)
	}
	var entries []SafetensorsWriteEntry
	// Didaftarkan sebelum loop: kegagalan di tengah loop (nama logis hilang,
	// dtype campur) tetap menutup tensor yang sudah diambil dari state dict.
	defer func() {
		for _, entry := range entries {
			_ = entry.Tensor.Close()
		}
	}()
	var exportDType dtype.DType = dtype.Invalid
	for _, actual := range state.Names() {
		logical, ok := inverse[actual]
		if !ok {
			// Buffer RoPE (cosine/sine) dibangun ulang deterministik oleh
			// konstruktor attention dan tidak ada di checkpoint HF.
			if strings.Contains(actual, ".rotary.") {
				continue
			}
			return nil, fmt.Errorf("%w: model parameter %q has no logical name for export", errs.ErrInvalidState, actual)
		}
		hfName, ok := HFKeyForLogical(logical)
		if !ok {
			return nil, fmt.Errorf("%w: logical parameter %q has no Hugging Face key", errs.ErrInvalidState, logical)
		}
		value, err := state.Get(actual)
		if err != nil {
			return nil, err
		}
		meta, err := value.Metadata()
		if err != nil {
			_ = value.Close()
			return nil, err
		}
		if exportDType == dtype.Invalid {
			exportDType = meta.DType()
		} else if meta.DType() != exportDType {
			_ = value.Close()
			return nil, fmt.Errorf("%w: mixed parameter dtypes (%v vs %v) cannot be exported in one bundle", errs.ErrUnsupportedDType, exportDType, meta.DType())
		}
		entries = append(entries, SafetensorsWriteEntry{Name: hfName, Tensor: value})
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name < entries[j].Name })

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := WriteSafetensorsFile(filepath.Join(dir, ModelBundleWeightsFile), entries, nil, DefaultSafetensorsLimits()); err != nil {
		return nil, err
	}
	configBytes, err := exportConfigJSON(plan, exportDType)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(dir, ModelBundleConfigFile), configBytes, 0o644); err != nil {
		return nil, err
	}
	generationBytes, err := exportGenerationJSON(plan)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(dir, ModelBundleGenerationFile), generationBytes, 0o644); err != nil {
		return nil, err
	}
	var tokenizerAssets []string
	seenAssets := map[string]bool{}
	for _, sourcePath := range opts.TokenizerFiles {
		base := filepath.Base(sourcePath)
		if !knownTokenizerAssetFiles[base] {
			return nil, fmt.Errorf("%w: unknown tokenizer asset %q", errs.ErrInvalidArgument, base)
		}
		if seenAssets[base] {
			return nil, fmt.Errorf("%w: duplicate tokenizer asset %q", errs.ErrInvalidArgument, base)
		}
		seenAssets[base] = true
		data, err := readBoundedFile(sourcePath, maxBundleFileBytes)
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(filepath.Join(dir, base), data, 0o644); err != nil {
			return nil, err
		}
		tokenizerAssets = append(tokenizerAssets, base)
	}
	sort.Strings(tokenizerAssets)

	var adapterInfo *AdapterManifestInfo
	if opts.Adapter != nil {
		data, err := opts.Adapter.MarshalState()
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(filepath.Join(dir, ModelBundleAdapterFile), data, 0o644); err != nil {
			return nil, err
		}
		adapterInfo = &AdapterManifestInfo{File: ModelBundleAdapterFile, RootName: opts.Adapter.Name()}
		if wrappers := opts.Adapter.Wrappers(); len(wrappers) > 0 {
			first := wrappers[0]
			if first.A != nil {
				if meta, merr := first.A.Value().Metadata(); merr == nil {
					dims := meta.Shape().Dims()
					if len(dims) == 2 {
						adapterInfo.Rank = dims[0]
					}
				}
			}
			adapterInfo.Alpha = first.Scale * float64(adapterInfo.Rank)
		}
	}

	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		return nil, fmt.Errorf("%w: decoder-only descriptor missing", errs.ErrInvalidState)
	}
	report := &ModelLoadReport{
		Architecture:      plan.Architecture.ModelType,
		DescriptorID:      desc.ID,
		DescriptorVersion: desc.Version,
		TiedWeights:       model.Head != nil && model.Head.Tied(),
		LoadedKeys:        len(entries),
		TargetDType:       exportDType.String(),
		SourceDTypes:      map[string]int{exportDType.String(): len(entries)},
	}
	manifest := ModelManifestFor(plan, report, opts.Revision, tokenizerAssets, []string{ModelBundleWeightsFile}, opts.VocabularyDigest)
	manifest.Adapter = adapterInfo
	if err := manifest.Validate(); err != nil {
		return nil, err
	}
	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(dir, ModelBundleManifestFile), manifestBytes, 0o644); err != nil {
		return nil, err
	}
	return &manifest, nil
}

func parseManifestDType(s string) (dtype.DType, error) {
	for _, candidate := range []dtype.DType{dtype.Float32, dtype.Float64, dtype.Float16, dtype.BFloat16} {
		if candidate.String() == s {
			return candidate, nil
		}
	}
	return dtype.Invalid, fmt.Errorf("%w: unknown manifest dtype %q", errs.ErrInvalidArgument, s)
}

// LoadModelBundle memuat bundle yang ditulis ExportDecoderOnlyModel:
// manifest divalidasi, config dan generation metadata diurai ulang,
// bobot dimuat ketat melalui jalur BuildAndLoadDecoderOnlyModel, dan bila
// bundle memuat adapter, injeksi LoRA diterapkan dengan opsi yang sama
// seperti saat ekspor sebelum state adapter dimuat. injectOpts wajib
// non-nil bila bundle berisi adapter.
func LoadModelBundle(ctx context.Context, dir string, injectOpts *peft.InjectLoRAOptions) (*transformer.DecoderOnlyModel, *peft.Adapter, *ModelLoadManifest, error) {
	if ctx == nil {
		return nil, nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	manifestData, err := readBoundedFile(filepath.Join(dir, ModelBundleManifestFile), maxBundleFileBytes)
	if err != nil {
		return nil, nil, nil, err
	}
	var manifest ModelLoadManifest
	if err := json.Unmarshal(manifestData, &manifest); err != nil {
		return nil, nil, nil, fmt.Errorf("%w: decode model manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := manifest.Validate(); err != nil {
		return nil, nil, nil, err
	}
	config, err := ReadHuggingFaceConfigFile(filepath.Join(dir, ModelBundleConfigFile), DefaultHuggingFaceLimits())
	if err != nil {
		return nil, nil, nil, err
	}
	var generationMetadata *HuggingFaceGenerationMetadata
	if data, rerr := readBoundedFile(filepath.Join(dir, ModelBundleGenerationFile), maxBundleFileBytes); rerr == nil {
		generationMetadata, err = ParseHuggingFaceGeneration(data, DefaultHuggingFaceLimits())
		if err != nil {
			return nil, nil, nil, err
		}
	} else if !os.IsNotExist(rerr) {
		return nil, nil, nil, rerr
	}
	plan, err := ResolveHuggingFacePlan(config, generationMetadata)
	if err != nil {
		return nil, nil, nil, err
	}
	// Bangun indeks nama-ke-shard dari header shard saja. Payload dibaca
	// sekali oleh loader ketat setelah indeks lengkap; membaca berkas penuh
	// di sini akan menggandakan I/O bobot.
	weightMap := map[string]string{}
	for _, shard := range manifest.WeightShards {
		if err := validateShardFileName(shard); err != nil {
			return nil, nil, nil, err
		}
		if err := CheckWeightSourceSupported(shard); err != nil {
			return nil, nil, nil, err
		}
		names, rerr := ReadSafetensorsNames(filepath.Join(dir, shard), DefaultSafetensorsLimits())
		if rerr != nil {
			return nil, nil, nil, fmt.Errorf("read shard %q header: %w", shard, rerr)
		}
		for _, name := range names {
			weightMap[name] = shard
		}
	}
	indexJSON, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		return nil, nil, nil, err
	}
	index, err := ParseSafetensorsIndex(indexJSON, DefaultSafetensorsIndexLimits())
	if err != nil {
		return nil, nil, nil, err
	}
	targetDType, err := parseManifestDType(manifest.LoadDType)
	if err != nil {
		return nil, nil, nil, err
	}
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir, index, ModelBuildOptions{DType: targetDType})
	if err != nil {
		return nil, nil, nil, err
	}
	fail := func(err error) (*transformer.DecoderOnlyModel, *peft.Adapter, *ModelLoadManifest, error) {
		_ = model.Close()
		return nil, nil, nil, err
	}
	if manifest.Adapter == nil {
		return model, nil, &manifest, nil
	}
	if injectOpts == nil {
		return fail(fmt.Errorf("%w: bundle contains an adapter but no injection options were given", errs.ErrInvalidArgument))
	}
	adapter, err := peft.NewAdapter(manifest.Adapter.RootName)
	if err != nil {
		return fail(err)
	}
	failAdapter := func(err error) (*transformer.DecoderOnlyModel, *peft.Adapter, *ModelLoadManifest, error) {
		_ = adapter.Close()
		return fail(err)
	}
	if _, err := peft.InjectLoRAIntoDecoderOnly(model, adapter, *injectOpts); err != nil {
		return failAdapter(err)
	}
	adapterData, err := readBoundedFile(filepath.Join(dir, manifest.Adapter.File), 64<<20)
	if err != nil {
		return failAdapter(err)
	}
	if err := adapter.LoadState(adapterData); err != nil {
		return failAdapter(err)
	}
	return model, adapter, &manifest, nil
}
