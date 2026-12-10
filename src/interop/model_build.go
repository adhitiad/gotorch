package interop

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/nn"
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
	// LoadMode adalah kebijakan kelengkapan kunci checkpoint. Nilai
	// kosong berarti strict. Permissive hanya mengabaikan tensor ekstra
	// yang tidak dikenal; parameter yang hilang tidak pernah
	// diinisialisasi diam-diam (lihat CheckpointLoadMode).
	LoadMode CheckpointLoadMode
	// LoadLimits membatasi pemuatan shard oleh loader ketat. Struct
	// nol berarti DefaultSafetensorsLoadLimits.
	LoadLimits SafetensorsLoadLimits
	// IndexLimits dan FileLimits hanya dipakai oleh
	// BuildAndLoadDecoderOnlyModelFromDirectory saat me-resolve layout
	// berkas. Struct nol berarti default masing-masing.
	IndexLimits SafetensorsIndexLimits
	FileLimits  SafetensorsLimits
	// MaxMaterializedBytes membatasi estimasi payload checkpoint yang
	// dimaterialisasi pada entry point FromDirectory (byte sumber
	// tensor + byte hasil konversi dtype). Nol berarti memakai
	// LoadLimits.MaxTotalBytes yang efektif. Nilai negatif ditolak.
	// Batas ini tidak termasuk kerangka parameter model yang dialokasikan
	// builder sebelum pemuatan.
	MaxMaterializedBytes int64
	// MemoryBudget, bila tidak nil, dipakai sebagai gerbang admission
	// kategori heap: builder mereservasi estimasi kerangka model dan
	// entry FromDirectory mereservasi estimasi materialisasi payload.
	// Reservasi dilepas saat muat selesai (termasuk gagal); budget ini
	// mencatat puncak selama muat, bukan retensi model setelahnya.
	MemoryBudget *memory.Budget
	// CollectLoadMetrics mengaktifkan pengukuran fase muat pada
	// ModelLoadReport.Metrics. Nonaktif secara default.
	CollectLoadMetrics bool
}

func (o ModelBuildOptions) normalizedLoadLimits() SafetensorsLoadLimits {
	if o.LoadLimits == (SafetensorsLoadLimits{}) {
		return DefaultSafetensorsLoadLimits()
	}
	return o.LoadLimits
}

func (o ModelBuildOptions) normalizedIndexLimits() SafetensorsIndexLimits {
	if o.IndexLimits == (SafetensorsIndexLimits{}) {
		return DefaultSafetensorsIndexLimits()
	}
	return o.IndexLimits
}

func (o ModelBuildOptions) normalizedFileLimits() SafetensorsLimits {
	if o.FileLimits == (SafetensorsLimits{}) {
		return DefaultSafetensorsLimits()
	}
	return o.FileLimits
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
	// Field berikut ditambahkan di akhir struct demi kompatibilitas
	// literal posisional pemakai lama.
	LoadMode string                 `json:"load_mode"`
	Metrics  *CheckpointLoadMetrics `json:"metrics,omitempty"`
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
	loadMode, err := opts.LoadMode.Normalized()
	if err != nil {
		return nil, nil, err
	}
	loadLimits := opts.normalizedLoadLimits()
	if err := loadLimits.Validate(); err != nil {
		return nil, nil, err
	}
	if opts.MaxMaterializedBytes < 0 {
		return nil, nil, fmt.Errorf("%w: max materialized bytes must not be negative", errs.ErrInvalidArgument)
	}
	metrics := newCheckpointMetricsCollector(opts.CollectLoadMetrics)
	defer metrics.finish()
	if plan.AttentionBias {
		return nil, nil, fmt.Errorf("%w: Hugging Face attention_bias=true is not implemented by the decoder builder", errs.ErrUnsupportedOperation)
	}
	if plan.MLPBias {
		return nil, nil, fmt.Errorf("%w: Hugging Face mlp_bias=true is not implemented by the decoder builder", errs.ErrUnsupportedOperation)
	}
	if plan.RopeInterleaved {
		return nil, nil, fmt.Errorf("%w: Hugging Face rope_interleaved=true is not implemented", errs.ErrUnsupportedOperation)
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
	tied, err := ResolveCheckpointTiedWeights(plan.HasTieWordEmbeddings, plan.TieWordEmbeddings, hasLMHead, opts.TieWeights)
	if err != nil {
		return nil, nil, err
	}
	if opts.MemoryBudget != nil {
		skeletonBytes, err := checkpointSkeletonBytes(plan, targetDType, tied)
		if err != nil {
			return nil, nil, err
		}
		skeletonReservation, err := reserveCheckpointMemory(ctx, opts.MemoryBudget, skeletonBytes, "checkpoint skeleton")
		if err != nil {
			return nil, nil, err
		}
		defer releaseCheckpointReservation(skeletonReservation)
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
	expected, err := ExpectedCheckpointKeys(nameMap, tied)
	if err != nil {
		return fail(err)
	}
	state, diagnostics, err := LoadSafetensorsWeights(ctx, dir, index, SafetensorsLoadOptions{
		Expected: expected,
		Mapper:   NewDecoderOnlyWeightMapper(nameMap),
		Strict:   loadMode == CheckpointLoadStrict,
		OnPhaseStart: func(phase SafetensorsLoadPhase) {
			switch phase {
			case SafetensorsPhaseSelecting, SafetensorsPhaseMapping:
				metrics.begin(CheckpointPhaseTensorMapping)
			case SafetensorsPhaseReading:
				metrics.begin(CheckpointPhaseShardReads)
			}
		},
	}, loadLimits)
	if err != nil {
		return fail(err)
	}
	defer state.Close()
	metrics.begin(CheckpointPhaseConversion)
	if loadMode == CheckpointLoadPermissive && diagnostics != nil &&
		(len(diagnostics.Duplicates) > 0 || len(diagnostics.DuplicateTargets) > 0) {
		return fail(&WeightKeyError{Diagnostics: *diagnostics})
	}

	converted := nn.NewStateDict()
	// LoadStateDict menyalin setiap entri ke parameter model sebelum
	// mutasi apa pun, dan Put/Get StateDict juga menyalin. Karena itu
	// snapshot converted selalu dapat ditutup saat builder selesai,
	// baik pada kegagalan maupun keberhasilan; menahannya karena
	// "committed" hanya membocorkan tensor salinan per build.
	defer func() {
		_ = converted.Close()
	}()
	report := &ModelLoadReport{
		Architecture:      plan.Architecture.ModelType,
		DescriptorID:      desc.ID,
		DescriptorVersion: desc.Version,
		TiedWeights:       tied,
		TargetDType:       targetDType.String(),
		LoadMode:          string(loadMode),
		SourceDTypes:      map[string]int{},
	}
	// Peta parameter target dan nama checkpoint untuk verifikasi
	// pengikatan eksak per tensor di bawah. Logika diurutkan agar nama
	// checkpoint pada pesan error deterministik; pada mode tied entri
	// lm_head dilewati sehingga nama checkpoint embedding yang menang
	// untuk actual parameter bersama.
	targetParams := make(map[string]*nn.Parameter, len(model.Parameters()))
	for _, named := range model.Parameters() {
		targetParams[named.Name] = named.Parameter
	}
	logicalNames := make([]string, 0, len(nameMap))
	for logical := range nameMap {
		logicalNames = append(logicalNames, logical)
	}
	sort.Strings(logicalNames)
	hfNameByActual := make(map[string]string, len(nameMap))
	for _, logical := range logicalNames {
		if tied && logical == "lm_head.weight" {
			continue
		}
		hfName, ok := HFKeyForLogical(logical)
		if !ok {
			continue
		}
		if actual := nameMap[logical]; hfNameByActual[actual] == "" {
			hfNameByActual[actual] = hfName
		}
	}
	for _, name := range state.Names() {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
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
		// Verifikasi shape/dtype terhadap parameter target sebelum tensor
		// masuk snapshot dan sebelum model diterbitkan. LoadStateDict
		// tetap menjadi otoritas akhir; pemeriksaan ini hanya memberi
		// konteks nama checkpoint pada kegagalan.
		hfName := hfNameByActual[name]
		if hfName == "" {
			hfName = name
		}
		targetParam, knownTarget := targetParams[name]
		if !knownTarget {
			_ = convertedTensor.Close()
			_ = sourceTensor.Close()
			return fail(fmt.Errorf("%w: checkpoint weight %q maps to unknown model parameter %q", errs.ErrInvalidArgument, hfName, name))
		}
		targetMeta, metaErr := targetParam.Value().Metadata()
		if metaErr != nil {
			_ = convertedTensor.Close()
			_ = sourceTensor.Close()
			return fail(metaErr)
		}
		convMeta, metaErr := convertedTensor.Metadata()
		if metaErr != nil {
			_ = convertedTensor.Close()
			_ = sourceTensor.Close()
			return fail(metaErr)
		}
		if convMeta.DType() != targetDType {
			_ = convertedTensor.Close()
			_ = sourceTensor.Close()
			return fail(fmt.Errorf("%w: checkpoint weight %q has dtype %s, want %s", errs.ErrUnsupportedDType, hfName, convMeta.DType(), targetDType))
		}
		if !convMeta.Shape().Equal(targetMeta.Shape()) {
			_ = convertedTensor.Close()
			_ = sourceTensor.Close()
			return fail(fmt.Errorf("%w: checkpoint weight %q has shape %v, want %v", errs.ErrGradientShapeMismatch, hfName, convMeta.Shape().Dims(), targetMeta.Shape().Dims()))
		}
		putErr := converted.Put(name, convertedTensor)
		_ = convertedTensor.Close()
		_ = sourceTensor.Close()
		if putErr != nil {
			return fail(putErr)
		}
	}
	metrics.begin(CheckpointPhaseBinding)
	if err := ctx.Err(); err != nil {
		return fail(err)
	}
	// Pengikatan eksak: himpunan nama aktual yang terkonversi harus
	// sama persis dengan himpunan actual parameter logis model
	// (tied/shared dihitung sekali). Loader strict sudah menjamin
	// sebagian besar ini; pemeriksaan ini adalah gerbang terakhir
	// sebelum mutasi parameter apa pun.
	{
		convertedSet := make(map[string]struct{}, len(converted.Names()))
		for _, name := range converted.Names() {
			convertedSet[name] = struct{}{}
		}
		var missingActual, unexpectedActual []string
		for actual := range hfNameByActual {
			if _, ok := convertedSet[actual]; !ok {
				missingActual = append(missingActual, actual)
			}
		}
		for _, name := range converted.Names() {
			if _, ok := hfNameByActual[name]; !ok {
				unexpectedActual = append(unexpectedActual, name)
			}
		}
		if len(missingActual) > 0 || len(unexpectedActual) > 0 {
			sort.Strings(missingActual)
			sort.Strings(unexpectedActual)
			missingCheckpoint := make([]string, 0, len(missingActual))
			for _, actual := range missingActual {
				if hfName := hfNameByActual[actual]; hfName != "" {
					missingCheckpoint = append(missingCheckpoint, hfName)
				} else {
					missingCheckpoint = append(missingCheckpoint, actual)
				}
			}
			sort.Strings(missingCheckpoint)
			return fail(fmt.Errorf("%w: converted checkpoint parameters do not match model parameters: missing checkpoint keys %s, unexpected %s", errs.ErrInvalidArgument, formatCheckpointNameList(missingCheckpoint), formatCheckpointNameList(unexpectedActual)))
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
			if diagnostics != nil && len(diagnostics.Missing) > 0 {
				return fail(fmt.Errorf("%w: model parameter %q was not loaded; missing checkpoint keys %v", errs.ErrInvalidArgument, named.Name, diagnostics.Missing))
			}
			return fail(fmt.Errorf("%w: model parameter %q was not loaded", errs.ErrInvalidArgument, named.Name))
		}
	}
	report.LoadedKeys = len(converted.Names())
	report.Metrics = metrics.snapshot()
	return model, report, nil
}
