package interop

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// BuildAndLoadQuantizedDecoderOnlyModel membangun model decoder-only dari
// checkpoint Safetensors terkuantisasi GPTQ/AWQ/EXL2 di satu direktori
// (config.json + satu berkas model.safetensors atau output.safetensors).
// Seluruh Linear terkuantisasi terdekode lebih dulu dengan metadata T41.1
// (fallback dekuantisasi eksplisit — tidak ada kernel packed di jalur ini),
// lalu diikat lewat gerbang binding yang sama dengan builder dense
// (bindLoadedStateToDecoderModel): kunci hilang/ekstra/duplikat atau
// bentuk/dtype salah menggagalkan pemuatan tanpa menerbitkan model.
// Checkpoint sharded terkuantisasi tidak didukung entry ini.
//
// Ownership: semua tensor sumber dan semua tensor hasil dekuantisasi
// dimiliki fungsi ini dan ditutup sebelum kembali (pada sukses maupun
// gagal); builder menyalin nilai ke parameter model sebelum itu, jadi
// model yang dikembalikan tidak bergantung pada tensor sumber mana pun.
// Context diperiksa antar-Linear; pembatalan tidak menerbitkan model.
// LoadMode pada opts divalidasi tetapi jalur ini selalu strict.
func BuildAndLoadQuantizedDecoderOnlyModel(ctx context.Context, dir string, opts ModelBuildOptions) (*transformer.DecoderOnlyModel, *ModelLoadReport, error) {
	if ctx == nil {
		return nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(dir) == "" {
		return nil, nil, fmt.Errorf("%w: quantized checkpoint directory is required", errs.ErrInvalidArgument)
	}
	if _, err := opts.LoadMode.Normalized(); err != nil {
		return nil, nil, err
	}
	loadLimits := opts.normalizedLoadLimits()
	if err := loadLimits.Validate(); err != nil {
		return nil, nil, err
	}
	if opts.MaxMaterializedBytes < 0 {
		return nil, nil, fmt.Errorf("%w: max materialized bytes must not be negative", errs.ErrInvalidArgument)
	}
	materializedLimit := opts.MaxMaterializedBytes
	if materializedLimit == 0 {
		materializedLimit = loadLimits.MaxTotalBytes
	}

	configData, err := readHuggingFaceFile(filepath.Join(dir, "config.json"), DefaultHuggingFaceLimits())
	if err != nil {
		return nil, nil, err
	}
	config, err := ParseHuggingFaceConfig(configData, DefaultHuggingFaceLimits())
	if err != nil {
		return nil, nil, err
	}
	plan, err := ResolveHuggingFacePlan(config, nil)
	if err != nil {
		return nil, nil, err
	}
	rawQuant, found, err := HuggingFaceQuantizationConfigRaw(configData, DefaultHuggingFaceLimits())
	if err != nil {
		return nil, nil, err
	}
	if !found {
		return nil, nil, fmt.Errorf("%w: checkpoint in %s declares no quantization_config; use the dense checkpoint path", errs.ErrInvalidArgument, dir)
	}
	quantConfig, err := ParseHuggingFaceQuantizationConfig(rawQuant, DefaultHuggingFaceLimits())
	if err != nil {
		return nil, nil, err
	}
	weightsPath, err := quantizedWeightsPath(dir)
	if err != nil {
		return nil, nil, err
	}

	metrics := newCheckpointMetricsCollector(opts.CollectLoadMetrics)
	defer metrics.finish()
	metrics.begin(CheckpointPhaseShardReads)

	limits := quantizedFileLimits(opts)
	parsed, err := ReadSafetensorsFile(weightsPath, limits)
	if err != nil {
		return nil, nil, err
	}
	tensors := make(map[string]*tensor.Tensor)
	defer func() {
		for _, value := range tensors {
			_ = value.Close()
		}
	}()
	for _, name := range parsed.Names() {
		value, err := parsed.Tensor(name)
		if err != nil {
			return nil, nil, fmt.Errorf("load quantized tensor %q: %w", name, err)
		}
		tensors[name] = value
	}

	metrics.begin(CheckpointPhaseConversion)
	dense, owned, err := dequantizeCheckpointTensors(ctx, plan, quantConfig, tensors, materializedLimit, opts)
	if err != nil {
		return nil, nil, err
	}
	// Tensor hasil dekuantisasi (owned) ditutup di semua jalur keluar;
	// Put pada mapping di bawah menyalin nilai, jadi penutupan di akhir
	// fungsi aman pada sukses maupun gagal (termasuk entri yang dilewati
	// karena tied lm_head).
	defer func() {
		for name, value := range dense {
			if owned[name] {
				_ = value.Close()
			}
		}
	}()

	hasLMHead := false
	hasAttentionBiasWeights := false
	for name := range tensors {
		if name == "lm_head.weight" || strings.HasSuffix(name, ".q_weight") && strings.HasPrefix(name, "lm_head.") {
			hasLMHead = true
		}
		if strings.HasSuffix(name, ".q_proj.bias") || strings.HasSuffix(name, ".k_proj.bias") || strings.HasSuffix(name, ".v_proj.bias") {
			hasAttentionBiasWeights = true
		}
	}
	if plan.HasAttentionBias && !plan.AttentionBias && hasAttentionBiasWeights {
		return nil, nil, fmt.Errorf("%w: checkpoint contains attention bias tensors but attention_bias=false is explicitly declared", errs.ErrInvalidArgument)
	}
	effectiveAttentionBias := plan.AttentionBias || hasAttentionBiasWeights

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
	// Bila config secara eksplisit menyatakan tie_word_embeddings=true,
	// tensor lm_head terpisah di checkpoint adalah salinan tied yang
	// redundan (pola ekspor AWQ/EXL2): ia diabaikan seperti perilaku
	// transformers, bukan konflik. Override pemanggil tetap menang
	// lewat resolver di bawah (override tied + lm_head hadir = error).
	hasLMHeadForResolve := hasLMHead
	if opts.TieWeights == nil && plan.HasTieWordEmbeddings && plan.TieWordEmbeddings {
		hasLMHeadForResolve = false
	}
	tied, err := ResolveCheckpointTiedWeights(plan.HasTieWordEmbeddings, plan.TieWordEmbeddings, hasLMHeadForResolve, opts.TieWeights)
	if err != nil {
		return nil, nil, err
	}
	if opts.MemoryBudget != nil {
		skeletonBytes, err := checkpointSkeletonBytes(plan, targetDType, tied, effectiveAttentionBias)
		if err != nil {
			return nil, nil, err
		}
		skeletonReservation, err := reserveCheckpointMemory(ctx, opts.MemoryBudget, skeletonBytes, "quantized checkpoint skeleton")
		if err != nil {
			return nil, nil, err
		}
		defer releaseCheckpointReservation(skeletonReservation)
	}
	tiePtr := tied
	attnBiasPtr := effectiveAttentionBias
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
		AttentionBias:   &attnBiasPtr,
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
	if _, err := ExpectedCheckpointKeys(nameMap, tied); err != nil {
		return fail(err)
	}

	// Petakan tensor dense (nama sumber HF) ke nama aktual parameter
	// secara ketat: tidak dikenal atau duplikat adalah error sebelum
	// mutasi parameter apa pun. Put menyalin nilai, sehingga tensor
	// sumber dapat ditutup setelah snapshot terisi.
	mapper := NewDecoderOnlyWeightMapper(nameMap)
	state := nn.NewStateDict()
	defer func() { _ = state.Close() }()
	seenActual := make(map[string]string)
	denseNames := make([]string, 0, len(dense))
	for name := range dense {
		denseNames = append(denseNames, name)
	}
	sort.Strings(denseNames)
	for _, name := range denseNames {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		if tied && name == "lm_head.weight" {
			continue
		}
		actual, ok := mapper.Map(name)
		if !ok {
			return fail(fmt.Errorf("%w: quantized checkpoint tensor %q maps to no model parameter", errs.ErrInvalidArgument, name))
		}
		if previous, duplicate := seenActual[actual]; duplicate {
			return fail(fmt.Errorf("%w: quantized checkpoint tensors %q and %q both map to parameter %q", errs.ErrInvalidArgument, previous, name, actual))
		}
		seenActual[actual] = name
		if err := state.Put(actual, dense[name]); err != nil {
			return fail(err)
		}
	}

	report, err := bindLoadedStateToDecoderModel(ctx, plan, model, desc, tied, targetDType, CheckpointLoadStrict, nameMap, state, nil, metrics)
	if err != nil {
		return nil, nil, err
	}
	if opts.PackedQuantizedWeights {
		// Opt-in: LM head (untied) memakai modul packed inference-only dari
		// bobot GPTQ/AWQ/EXL2; dense head sudah di-bind lebih dulu lalu
		// proyektornya diganti (peak memuat dense sekali, steady-state packed).
		if err := bindPackedLMHead(model, quantConfig, tensors, tied); err != nil {
			return nil, nil, err
		}
	}
	return model, report, nil
}

func quantizedFileLimits(opts ModelBuildOptions) SafetensorsLimits {
	if opts.FileLimits != (SafetensorsLimits{}) {
		return opts.FileLimits
	}
	limits := DefaultSafetensorsLimits()
	limits.MaxFileBytes = 2 << 30
	limits.MaxElements = 1 << 40
	limits.MaxTensors = 8192
	return limits
}

func quantizedWeightsPath(dir string) (string, error) {
	candidates := []string{"model.safetensors", "output.safetensors"}
	var found []string
	for _, name := range candidates {
		path := filepath.Join(dir, name)
		info, err := os.Stat(path)
		if err == nil && info.Mode().IsRegular() {
			found = append(found, path)
		} else if err != nil && !os.IsNotExist(err) {
			return "", artifactStatError("stat quantized weights file", err)
		}
	}
	if len(found) == 0 {
		return "", fmt.Errorf("%w: no single-file quantized weights (model.safetensors or output.safetensors) in %s", errs.ErrInvalidArgument, dir)
	}
	if len(found) > 1 {
		return "", fmt.Errorf("%w: ambiguous quantized weights files in %s: %v", errs.ErrInvalidArgument, dir, found)
	}
	if _, err := os.Stat(filepath.Join(dir, "safetensors.index.json")); err == nil {
		return "", fmt.Errorf("%w: sharded quantized checkpoints are not supported by this entry point", errs.ErrUnsupportedOperation)
	}
	return found[0], nil
}
