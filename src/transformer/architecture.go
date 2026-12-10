package transformer

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ArchitectureVersion adalah versi skema deskriptor arsitektur dan
// ModelConfig pada rilis ini. Perubahan semantik deskriptor/config yang
// tidak kompatibel wajib menaikkan versi ini.
const ArchitectureVersion = 1

// Kind arsitektur yang didukung registry bawaan.
const (
	ArchitectureKindEncoder        = "encoder"
	ArchitectureKindDecoderOnly    = "decoder-only"
	ArchitectureKindEncoderDecoder = "encoder-decoder"
)

// Nilai komponen yang dikenal deskriptor dan ModelConfig.
const (
	ComponentNormLayer       = "layer"
	ComponentNormRMS         = "rms"
	ComponentFFNGELU         = "gelu"
	ComponentFFNGELUTanh     = "gelu_tanh"
	ComponentFFNSwiGLU       = "swiglu"
	ComponentPositionRoPE    = "rope"
	ComponentPositionLearned = "learned"
	ComponentPositionNone    = "none"
)

// ArchitectureDescriptor adalah deskripsi terversi satu keluarga arsitektur:
// jenis stack serta komponen norm/FFN/posisi yang menjadi default-nya.
// Deskriptor adalah metadata deklaratif; konstruksi model tetap melewati
// validasi ModelConfig penuh sebelum alokasi apa pun.
type ArchitectureDescriptor struct {
	ID          string
	Version     int
	Kind        string
	Norm        string
	FeedForward string
	Position    string
	// LMHead menyatakan model memasang output head linear ke vocabulary
	// (decoder-only dan encoder-decoder default true).
	LMHead bool
	// TiedWeights menyatakan default LM head berbagi parameter dengan
	// token embedding bila LMHead true.
	TiedWeights bool
	// AttentionBias menyatakan proyeksi query/key/value attention memakai
	// bias (mis. Qwen2). Default false (Llama/Mistral style bias-free).
	AttentionBias bool
	// NormEpsilon adalah epsilon normalisasi; nol berarti default nn
	// (1e-5). Arsitektur dengan epsilon metadata eksplisit (mis. Qwen2
	// 1e-6) mengisinya untuk paritas numerik.
	NormEpsilon float64
	Description string
}

// Validate memeriksa satu deskriptor.
func (d ArchitectureDescriptor) Validate() error {
	if strings.TrimSpace(d.ID) == "" {
		return fmt.Errorf("%w: architecture id is required", errs.ErrInvalidArgument)
	}
	if d.Version < 1 {
		return fmt.Errorf("%w: architecture %q version %d must be >= 1", errs.ErrInvalidArgument, d.ID, d.Version)
	}
	switch d.Kind {
	case ArchitectureKindEncoder, ArchitectureKindDecoderOnly, ArchitectureKindEncoderDecoder:
	default:
		return fmt.Errorf("%w: architecture %q has unknown kind %q", errs.ErrInvalidArgument, d.ID, d.Kind)
	}
	if d.Norm != ComponentNormLayer && d.Norm != ComponentNormRMS {
		return fmt.Errorf("%w: architecture %q has unknown norm %q", errs.ErrInvalidArgument, d.ID, d.Norm)
	}
	if d.FeedForward != ComponentFFNGELU && d.FeedForward != ComponentFFNGELUTanh && d.FeedForward != ComponentFFNSwiGLU {
		return fmt.Errorf("%w: architecture %q has unknown feed-forward %q", errs.ErrInvalidArgument, d.ID, d.FeedForward)
	}
	switch d.Position {
	case ComponentPositionRoPE, ComponentPositionLearned, ComponentPositionNone:
	default:
		return fmt.Errorf("%w: architecture %q has unknown position %q", errs.ErrInvalidArgument, d.ID, d.Position)
	}
	if d.Kind == ArchitectureKindEncoder && d.LMHead {
		return fmt.Errorf("%w: encoder architecture %q must not declare an LM head", errs.ErrInvalidArgument, d.ID)
	}
	if d.TiedWeights && !d.LMHead {
		return fmt.Errorf("%w: architecture %q ties weights without an LM head", errs.ErrInvalidArgument, d.ID)
	}
	if d.NormEpsilon < 0 {
		return fmt.Errorf("%w: architecture %q has negative norm epsilon %g", errs.ErrInvalidArgument, d.ID, d.NormEpsilon)
	}
	return nil
}

var (
	architectureMu       sync.RWMutex
	architectureRegistry = map[string]ArchitectureDescriptor{}

	builtinArchitectures = []ArchitectureDescriptor{
		{
			ID: "decoder-only", Version: ArchitectureVersion, Kind: ArchitectureKindDecoderOnly,
			Norm: ComponentNormRMS, FeedForward: ComponentFFNSwiGLU, Position: ComponentPositionRoPE,
			LMHead: true, TiedWeights: false,
			Description: "Decoder-only stack with causal attention, RMSNorm, SwiGLU and RoPE; the generic shape behind llama/mistral/qwen2-style models.",
		},
		{
			ID: "encoder", Version: ArchitectureVersion, Kind: ArchitectureKindEncoder,
			Norm: ComponentNormLayer, FeedForward: ComponentFFNGELU, Position: ComponentPositionLearned,
			Description: "Encoder stack with LayerNorm, GELU feed-forward and learned positional embeddings.",
		},
		{
			ID: "encoder-decoder", Version: ArchitectureVersion, Kind: ArchitectureKindEncoderDecoder,
			Norm: ComponentNormLayer, FeedForward: ComponentFFNGELU, Position: ComponentPositionLearned,
			LMHead:      true,
			Description: "Encoder-decoder stack with cross-attention, LayerNorm, GELU feed-forward and learned positional embeddings.",
		},
	}
)

func init() {
	for _, desc := range builtinArchitectures {
		architectureRegistry[architectureKey(desc.ID, desc.Version)] = desc
	}
}

func architectureKey(id string, version int) string {
	return fmt.Sprintf("%s@v%d", id, version)
}

// BuiltinArchitectures mengembalikan salinan deskriptor bawaan terurut ID.
func BuiltinArchitectures() []ArchitectureDescriptor {
	architectureMu.RLock()
	defer architectureMu.RUnlock()
	out := make([]ArchitectureDescriptor, 0, len(architectureRegistry))
	for _, desc := range architectureRegistry {
		out = append(out, desc)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].ID != out[j].ID {
			return out[i].ID < out[j].ID
		}
		return out[i].Version < out[j].Version
	})
	return out
}

// LookupArchitecture mencari deskriptor berdasarkan ID dan versi. Versi 0
// memilih versi tertinggi yang terdaftar untuk ID tersebut.
func LookupArchitecture(id string, version int) (ArchitectureDescriptor, bool) {
	architectureMu.RLock()
	defer architectureMu.RUnlock()
	if version > 0 {
		desc, ok := architectureRegistry[architectureKey(id, version)]
		return desc, ok
	}
	var best ArchitectureDescriptor
	found := false
	for _, desc := range architectureRegistry {
		if desc.ID == id && (!found || desc.Version > best.Version) {
			best = desc
			found = true
		}
	}
	return best, found
}

// RegisterArchitecture mendaftarkan deskriptor kustom. Duplikat ID+versi
// ditolak; komponen yang tidak dikenal (norm/FFN/posisi/kind) ditolak oleh
// Validate sehingga konstruksi model tidak pernah melewati validasi
// tensor/autograd dengan jenis komponen karangan.
func RegisterArchitecture(desc ArchitectureDescriptor) error {
	if err := desc.Validate(); err != nil {
		return err
	}
	architectureMu.Lock()
	defer architectureMu.Unlock()
	key := architectureKey(desc.ID, desc.Version)
	if _, exists := architectureRegistry[key]; exists {
		return fmt.Errorf("%w: architecture %q version %d already registered", errs.ErrInvalidArgument, desc.ID, desc.Version)
	}
	architectureRegistry[key] = desc
	return nil
}
