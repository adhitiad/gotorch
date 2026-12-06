package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Identifikator arsitektur GoTorch yang menjadi target pemetaan config Hugging Face.
const (
	GoTorchArchTransformerEncoderStack = "transformer.encoder_stack"
	GoTorchArchTransformerDecoderBlock = "transformer.decoder_block"
)

// HuggingFaceNorm menandai normalisasi yang diperlukan sebuah arsitektur.
type HuggingFaceNorm string

const (
	HuggingFaceNormLayer HuggingFaceNorm = "layer_norm"
	HuggingFaceNormRMS   HuggingFaceNorm = "rms_norm"
)

// Validate memeriksa apakah normalisasi dikenal.
func (n HuggingFaceNorm) Validate() error {
	switch n {
	case HuggingFaceNormLayer, HuggingFaceNormRMS:
		return nil
	default:
		return fmt.Errorf("%w: unknown Hugging Face norm %q", errs.ErrInvalidArgument, n)
	}
}

// HuggingFaceFeedForward menandai jenis feed-forward yang diperlukan sebuah arsitektur.
type HuggingFaceFeedForward string

const (
	HuggingFaceFeedForwardGELU     HuggingFaceFeedForward = "gelu"
	HuggingFaceFeedForwardGELUTanh HuggingFaceFeedForward = "gelu_tanh"
	HuggingFaceFeedForwardSwiGLU   HuggingFaceFeedForward = "swiglu"
)

// Validate memeriksa apakah jenis feed-forward dikenal.
func (f HuggingFaceFeedForward) Validate() error {
	switch f {
	case HuggingFaceFeedForwardGELU, HuggingFaceFeedForwardGELUTanh, HuggingFaceFeedForwardSwiGLU:
		return nil
	default:
		return fmt.Errorf("%w: unknown Hugging Face feed-forward %q", errs.ErrInvalidArgument, f)
	}
}

// HuggingFacePosition menandai skema posisi yang diperlukan sebuah arsitektur.
type HuggingFacePosition string

const (
	HuggingFacePositionLearned HuggingFacePosition = "learned"
	HuggingFacePositionRoPE    HuggingFacePosition = "rope"
)

// Validate memeriksa apakah skema posisi dikenal.
func (p HuggingFacePosition) Validate() error {
	switch p {
	case HuggingFacePositionLearned, HuggingFacePositionRoPE:
		return nil
	default:
		return fmt.Errorf("%w: unknown Hugging Face position scheme %q", errs.ErrInvalidArgument, p)
	}
}

// HuggingFaceArchitecture memetakan model_type dan nama kelas Hugging Face ke
// arsitektur GoTorch yang terdaftar. Status menggambarkan pemetaan config,
// bukan ketersediaan model lengkap atau beban bobot.
type HuggingFaceArchitecture struct {
	ModelType   string                 `json:"model_type"`
	HFClasses   []string               `json:"hf_classes"`
	GoTorchArch string                 `json:"gotorch_arch"`
	Status      SupportStatus          `json:"status"`
	Norm        HuggingFaceNorm        `json:"norm"`
	FeedForward HuggingFaceFeedForward `json:"feed_forward"`
	Position    HuggingFacePosition    `json:"position"`
	DTypes      []dtype.DType          `json:"dtypes"`
	Notes       string                 `json:"notes,omitempty"`
}

// SupportsDType melaporkan apakah dtype didukung oleh pemetaan ini.
func (m HuggingFaceArchitecture) SupportsDType(value dtype.DType) bool {
	for _, supported := range m.DTypes {
		if supported == value {
			return true
		}
	}
	return false
}

// Validate memeriksa satu entri pemetaan arsitektur.
func (m HuggingFaceArchitecture) Validate() error {
	if m.ModelType == "" {
		return fmt.Errorf("%w: Hugging Face model_type is required", errs.ErrInvalidArgument)
	}
	if len(m.HFClasses) == 0 {
		return fmt.Errorf("%w: %s has no Hugging Face classes", errs.ErrInvalidArgument, m.ModelType)
	}
	seenClass := make(map[string]struct{}, len(m.HFClasses))
	for _, class := range m.HFClasses {
		if class == "" {
			return fmt.Errorf("%w: %s has an empty Hugging Face class", errs.ErrInvalidArgument, m.ModelType)
		}
		if _, exists := seenClass[class]; exists {
			return fmt.Errorf("%w: %s repeats class %q", errs.ErrInvalidArgument, m.ModelType, class)
		}
		seenClass[class] = struct{}{}
	}
	switch m.GoTorchArch {
	case GoTorchArchTransformerEncoderStack, GoTorchArchTransformerDecoderBlock:
	default:
		return fmt.Errorf("%w: unknown GoTorch architecture %q", errs.ErrInvalidState, m.GoTorchArch)
	}
	if err := m.Status.Validate(); err != nil {
		return fmt.Errorf("%s status: %w", m.ModelType, err)
	}
	if err := m.Norm.Validate(); err != nil {
		return err
	}
	if err := m.FeedForward.Validate(); err != nil {
		return err
	}
	if err := m.Position.Validate(); err != nil {
		return err
	}
	if len(m.DTypes) == 0 {
		return fmt.Errorf("%w: %s has no declared dtypes", errs.ErrInvalidArgument, m.ModelType)
	}
	seenDType := make(map[dtype.DType]struct{}, len(m.DTypes))
	for _, value := range m.DTypes {
		if !value.Valid() {
			return fmt.Errorf("%w: %s declares invalid dtype", errs.ErrUnsupportedDType, m.ModelType)
		}
		if _, exists := seenDType[value]; exists {
			return fmt.Errorf("%w: %s repeats dtype %s", errs.ErrInvalidArgument, m.ModelType, value)
		}
		seenDType[value] = struct{}{}
	}
	return nil
}

func cloneHuggingFaceArchitecture(m HuggingFaceArchitecture) HuggingFaceArchitecture {
	m.HFClasses = append([]string(nil), m.HFClasses...)
	m.DTypes = append([]dtype.DType(nil), m.DTypes...)
	return m
}

var huggingFaceDTypes = []dtype.DType{dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64}

// huggingFaceArchitectureMatrix adalah daftar tertutup model Hugging Face yang
// pemetaan config-nya diimplementasikan oleh P11-008.
var huggingFaceArchitectureMatrix = []HuggingFaceArchitecture{
	{
		ModelType: "llama", HFClasses: []string{"LlamaModel", "LlamaForCausalLM"},
		GoTorchArch: GoTorchArchTransformerDecoderBlock, Status: StatusExperimental,
		Norm: HuggingFaceNormRMS, FeedForward: HuggingFaceFeedForwardSwiGLU,
		Position: HuggingFacePositionRoPE, DTypes: huggingFaceDTypes,
		Notes: "decoder-only builder available (BuildAndLoadDecoderOnlyModel); status remains experimental until real-checkpoint parity exists",
	},
	{
		ModelType: "mistral", HFClasses: []string{"MistralModel", "MistralForCausalLM"},
		GoTorchArch: GoTorchArchTransformerDecoderBlock, Status: StatusExperimental,
		Norm: HuggingFaceNormRMS, FeedForward: HuggingFaceFeedForwardSwiGLU,
		Position: HuggingFacePositionRoPE, DTypes: huggingFaceDTypes,
		Notes: "decoder-only builder available (BuildAndLoadDecoderOnlyModel); status remains experimental until real-checkpoint parity exists",
	},
	{
		ModelType: "qwen2", HFClasses: []string{"Qwen2Model", "Qwen2ForCausalLM"},
		GoTorchArch: GoTorchArchTransformerDecoderBlock, Status: StatusExperimental,
		Norm: HuggingFaceNormRMS, FeedForward: HuggingFaceFeedForwardSwiGLU,
		Position: HuggingFacePositionRoPE, DTypes: huggingFaceDTypes,
		Notes: "decoder-only builder available (BuildAndLoadDecoderOnlyModel); status remains experimental until real-checkpoint parity exists",
	},
	{
		ModelType: "bert", HFClasses: []string{"BertModel"},
		GoTorchArch: GoTorchArchTransformerEncoderStack, Status: StatusPlanned,
		Norm: HuggingFaceNormLayer, FeedForward: HuggingFaceFeedForwardGELU,
		Position: HuggingFacePositionLearned, DTypes: huggingFaceDTypes,
		Notes: "learned positional embeddings are not implemented",
	},
	{
		ModelType: "gpt2", HFClasses: []string{"GPT2Model", "GPT2LMHeadModel"},
		GoTorchArch: GoTorchArchTransformerDecoderBlock, Status: StatusPlanned,
		Norm: HuggingFaceNormLayer, FeedForward: HuggingFaceFeedForwardGELUTanh,
		Position: HuggingFacePositionLearned, DTypes: huggingFaceDTypes,
		Notes: "learned positional embeddings are not implemented; hidden_act gelu_new (tanh approximation)",
	},
}

// HuggingFaceArchitectures mengembalikan salinan pemetaan arsitektur aktif.
func HuggingFaceArchitectures() []HuggingFaceArchitecture {
	result := make([]HuggingFaceArchitecture, len(huggingFaceArchitectureMatrix))
	for i, entry := range huggingFaceArchitectureMatrix {
		result[i] = cloneHuggingFaceArchitecture(entry)
	}
	return result
}

// LookupHuggingFaceArchitecture mencari pemetaan berdasarkan model_type.
func LookupHuggingFaceArchitecture(modelType string) (HuggingFaceArchitecture, bool) {
	for _, entry := range huggingFaceArchitectureMatrix {
		if entry.ModelType == modelType {
			return cloneHuggingFaceArchitecture(entry), true
		}
	}
	return HuggingFaceArchitecture{}, false
}

// ValidateHuggingFaceArchitecture memeriksa model_type, kelas dan dtype yang
// diizinkan untuk pemetaan arsitektur aktif.
func ValidateHuggingFaceArchitecture(modelType, class string, value dtype.DType) (HuggingFaceArchitecture, error) {
	entry, ok := LookupHuggingFaceArchitecture(modelType)
	if !ok {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face model_type %q", errs.ErrUnsupportedOperation, modelType)
	}
	if entry.Status == StatusUnsupported || entry.Status == StatusPlanned {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face model_type %q is %s", errs.ErrUnsupportedOperation, modelType, entry.Status)
	}
	classKnown := false
	for _, allowed := range entry.HFClasses {
		if allowed == class {
			classKnown = true
			break
		}
	}
	if !classKnown {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face class %q for model_type %q", errs.ErrUnsupportedOperation, class, modelType)
	}
	if !entry.SupportsDType(value) {
		return HuggingFaceArchitecture{}, fmt.Errorf("%w: Hugging Face model_type %q with dtype %s", errs.ErrUnsupportedDType, modelType, value)
	}
	return entry, nil
}

func validateHuggingFaceArchitectureMatrix() error {
	if len(huggingFaceArchitectureMatrix) == 0 {
		return fmt.Errorf("%w: Hugging Face architecture matrix is empty", errs.ErrInvalidState)
	}
	seen := make(map[string]struct{}, len(huggingFaceArchitectureMatrix))
	for i, entry := range huggingFaceArchitectureMatrix {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		if _, exists := seen[entry.ModelType]; exists {
			return fmt.Errorf("%w: duplicate Hugging Face model_type %q", errs.ErrInvalidArgument, entry.ModelType)
		}
		seen[entry.ModelType] = struct{}{}
	}
	return nil
}
