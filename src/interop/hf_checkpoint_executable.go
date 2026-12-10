package interop

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// CheckpointStorageModeSafetensorsEagerCopy adalah mode penyimpanan
// jalur loading saat ini: payload dibaca penuh dan disalin ke tensor
// yang dimiliki model. Nilainya bagian dari summary deterministik.
const CheckpointStorageModeSafetensorsEagerCopy = "safetensors-eager-copy"

// CheckpointModelSummary adalah ringkasan deterministik satu model
// checkpoint yang berhasil dirakit: arsitektur, jumlah parameter unik
// (tied/shared dihitung satu kali), jumlah tensor checkpoint, jumlah
// kunci yang dimuat, dtype target, mode muat, mode penyimpanan,
// revisi sumber yang dinyatakan pemanggil, dan ukuran kosakata.
type CheckpointModelSummary struct {
	Architecture   string `json:"architecture"`
	ParameterCount int64  `json:"parameter_count"`
	TensorCount    int    `json:"tensor_count"`
	LoadedKeys     int    `json:"loaded_keys"`
	DType          string `json:"dtype"`
	LoadMode       string `json:"load_mode"`
	StorageMode    string `json:"storage_mode"`
	SourceRevision string `json:"source_revision"`
	VocabularySize int64  `json:"vocabulary_size"`
}

// String mengembalikan ringkasan satu baris yang deterministik.
func (s CheckpointModelSummary) String() string {
	return fmt.Sprintf("architecture=%s parameters=%d tensors=%d loaded_keys=%d dtype=%s load_mode=%s storage=%s revision=%s vocab=%d",
		s.Architecture, s.ParameterCount, s.TensorCount, s.LoadedKeys, s.DType, s.LoadMode, s.StorageMode, s.SourceRevision, s.VocabularySize)
}

// LoadedCheckpointModel adalah model executable hasil integrasi
// tokenizer T32.3: model terrakit, tokenizer yang tervalidasi terhadap
// plan, laporan muat, resolusi layout, dan ringkasan deterministik.
// Pemanggil menutup Model seperti pada builder biasa.
type LoadedCheckpointModel struct {
	Model      *transformer.DecoderOnlyModel
	Tokenizer  data.Tokenizer
	Report     *ModelLoadReport
	Resolution *CheckpointIndexResolution
	Summary    CheckpointModelSummary
}

func validateCheckpointTokenizer(tokenizer data.Tokenizer, plan *HuggingFacePlan) error {
	vocabSize := tokenizer.VocabSize()
	if vocabSize <= 0 {
		return fmt.Errorf("%w: checkpoint tokenizer vocabulary size must be positive", errs.ErrIncompatibleTokenizer)
	}
	if vocabSize != int64(plan.VocabularySize) {
		return fmt.Errorf("%w: checkpoint tokenizer vocabulary size %d does not match plan vocabulary size %d", errs.ErrIncompatibleTokenizer, vocabSize, plan.VocabularySize)
	}
	specials := tokenizer.SpecialTokens()
	names := make([]string, 0, len(specials))
	for name := range specials {
		names = append(names, name)
	}
	sort.Strings(names)
	specialIDs := make(map[int64]struct{}, len(specials))
	for _, name := range names {
		id := specials[name]
		if id < 0 || id >= vocabSize {
			return fmt.Errorf("%w: checkpoint tokenizer special token id %d is outside vocabulary size %d", errs.ErrIncompatibleTokenizer, id, vocabSize)
		}
		specialIDs[id] = struct{}{}
	}
	for _, group := range []struct {
		field string
		ids   []int64
	}{
		{"bos_token_id", plan.BOS},
		{"eos_token_id", plan.EOS},
		{"pad_token_id", plan.PAD},
	} {
		for _, id := range group.ids {
			if id < 0 || id >= vocabSize {
				return fmt.Errorf("%w: plan %s %d is outside tokenizer vocabulary size %d", errs.ErrIncompatibleTokenizer, group.field, id, vocabSize)
			}
			if _, ok := specialIDs[id]; !ok {
				return fmt.Errorf("%w: plan %s %d is not a tokenizer special token id", errs.ErrIncompatibleTokenizer, group.field, id)
			}
		}
	}
	return nil
}

func validateCheckpointModelTokenizer(model *transformer.DecoderOnlyModel, tokenizer data.Tokenizer, plan *HuggingFacePlan) error {
	cfg := model.ResolvedConfig()
	if cfg.VocabularySize != int64(plan.VocabularySize) || cfg.VocabularySize != tokenizer.VocabSize() {
		return fmt.Errorf("%w: model vocabulary size %d does not match plan/tokenizer size %d/%d", errs.ErrIncompatibleTokenizer, cfg.VocabularySize, plan.VocabularySize, tokenizer.VocabSize())
	}
	if cfg.HiddenDim != int64(plan.ModelDim) {
		return fmt.Errorf("%w: model hidden size %d does not match plan hidden size %d", errs.ErrIncompatibleTokenizer, cfg.HiddenDim, plan.ModelDim)
	}
	if model.Embedding == nil || model.Embedding.Weight == nil {
		return fmt.Errorf("%w: model has no embedding parameter", errs.ErrInvalidState)
	}
	embeddingMeta, err := model.Embedding.Weight.Value().Metadata()
	if err != nil {
		return err
	}
	if dims := embeddingMeta.Shape().Dims(); len(dims) != 2 || dims[0] != cfg.VocabularySize || dims[1] != cfg.HiddenDim {
		return fmt.Errorf("%w: model embedding shape %v does not match vocabulary/hidden %d/%d", errs.ErrIncompatibleTokenizer, dims, cfg.VocabularySize, cfg.HiddenDim)
	}
	if model.Head != nil {
		headWeight := model.Head.WeightParameter()
		if headWeight == nil {
			return fmt.Errorf("%w: model head has no weight parameter", errs.ErrInvalidState)
		}
		headMeta, err := headWeight.Value().Metadata()
		if err != nil {
			return err
		}
		if dims := headMeta.Shape().Dims(); len(dims) != 2 || dims[0] != cfg.VocabularySize || dims[1] != cfg.HiddenDim {
			return fmt.Errorf("%w: model output head shape %v does not match vocabulary/hidden %d/%d", errs.ErrIncompatibleTokenizer, dims, cfg.VocabularySize, cfg.HiddenDim)
		}
	}
	return nil
}

func buildCheckpointModelSummary(model *transformer.DecoderOnlyModel, report *ModelLoadReport, resolution *CheckpointIndexResolution, tokenizer data.Tokenizer, plan *HuggingFacePlan, sourceRevision string) (CheckpointModelSummary, error) {
	seen := make(map[*tensor.Tensor]struct{})
	var parameterCount int64
	for _, named := range model.Parameters() {
		value := named.Parameter.Value()
		if _, dup := seen[value]; dup {
			continue
		}
		seen[value] = struct{}{}
		meta, err := value.Metadata()
		if err != nil {
			return CheckpointModelSummary{}, err
		}
		numel, err := meta.Shape().Numel()
		if err != nil {
			return CheckpointModelSummary{}, err
		}
		if numel > maxSafetensorsInt64-parameterCount {
			return CheckpointModelSummary{}, fmt.Errorf("%w: checkpoint model parameter count overflows", errs.ErrShapeOverflow)
		}
		parameterCount += numel
	}
	tensorCount := report.LoadedKeys
	if resolution != nil {
		tensorCount = len(resolution.tensors)
	}
	return CheckpointModelSummary{
		Architecture:   plan.Architecture.ModelType,
		ParameterCount: parameterCount,
		TensorCount:    tensorCount,
		LoadedKeys:     report.LoadedKeys,
		DType:          report.TargetDType,
		LoadMode:       report.LoadMode,
		StorageMode:    CheckpointStorageModeSafetensorsEagerCopy,
		SourceRevision: sourceRevision,
		VocabularySize: tokenizer.VocabSize(),
	}, nil
}

// LoadExecutableHuggingFaceCheckpoint adalah integrasi T32.3: ia
// memuat checkpoint melalui entry point T32.2 dan hanya menyatakan
// hasilnya executable bila tokenizer yang diberikan adalah
// *data.HuggingFaceByteLevelTokenizer (tipe yang paritasnya terhadap
// tokenizer.json terpin dibuktikan oleh suite paritas di src/data),
// ukuran kosakatanya sama dengan plan, semua ID khusus plan adalah
// special token tokenizer, dan dimensi embedding/output-head model
// hasil rakitan cocok dengan kosakata dan hidden size plan. Kegagalan
// pada tahap mana pun menutup model hasil rakitan dan tidak
// menerbitkan LoadedCheckpointModel parsial.
func LoadExecutableHuggingFaceCheckpoint(ctx context.Context, plan *HuggingFacePlan, dir string, tokenizer data.Tokenizer, sourceRevision string, opts ModelBuildOptions) (*LoadedCheckpointModel, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if plan == nil {
		return nil, fmt.Errorf("%w: plan is required", errs.ErrInvalidArgument)
	}
	if tokenizer == nil {
		return nil, fmt.Errorf("%w: checkpoint tokenizer is required to declare a model executable", errs.ErrInvalidArgument)
	}
	if _, ok := tokenizer.(*data.HuggingFaceByteLevelTokenizer); !ok {
		return nil, fmt.Errorf("%w: executable checkpoint loading requires a HuggingFaceByteLevelTokenizer whose pipeline parity is established", errs.ErrUnsupportedTokenizer)
	}
	if err := validateCheckpointTokenizer(tokenizer, plan); err != nil {
		return nil, err
	}
	model, report, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(ctx, plan, dir, opts)
	if err != nil {
		return nil, err
	}
	if err := validateCheckpointModelTokenizer(model, tokenizer, plan); err != nil {
		_ = model.Close()
		return nil, err
	}
	summary, err := buildCheckpointModelSummary(model, report, resolution, tokenizer, plan, sourceRevision)
	if err != nil {
		_ = model.Close()
		return nil, err
	}
	return &LoadedCheckpointModel{
		Model:      model,
		Tokenizer:  tokenizer,
		Report:     report,
		Resolution: resolution,
		Summary:    summary,
	}, nil
}
