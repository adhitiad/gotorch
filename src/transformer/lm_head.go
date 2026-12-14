package transformer

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/storage"
)

// LMHead adalah output head linear ke vocabulary. Mode tied berbagi
// *nn.Parameter yang sama dengan token embedding (parameter tidak
// didaftarkan ulang pada modul ini, sehingga muatannya hanya muncul satu
// kali pada Parameters()/StateDict model sebagai embedding.weight);
// mode untied memiliki satu proyektor (default nn.Linear, dapat diganti
// PackedLinear lewat ReplaceLinear) yang terdaftar sebagai anak "linear".
type LMHead struct {
	*nn.ModuleBase
	linear Projector
	weight *nn.Parameter
	inDim  int64
	outDim int64
	tied   bool
}

// NewTiedLMHead membuat head yang berbobot sama dengan embedding.
// Dimensi output adalah ukuran vocabulary dari tabel embedding.
func NewTiedLMHead(name string, embedding *TokenEmbedding) (*LMHead, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	if embedding == nil || embedding.Weight == nil {
		_ = base.Close()
		return nil, fmt.Errorf("%w: tied LM head needs token embedding", errs.ErrInvalidArgument)
	}
	value := embedding.Weight.Value()
	if value == nil {
		_ = base.Close()
		return nil, errs.ErrInvalidState
	}
	meta, err := value.Metadata()
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 {
		_ = base.Close()
		return nil, fmt.Errorf("%w: embedding weight shape %v must be rank-2", errs.ErrInvalidShape, dims)
	}
	return &LMHead{ModuleBase: base, weight: embedding.Weight, inDim: dims[1], outDim: dims[0], tied: true}, nil
}

// NewLMHead membuat head linear untied dengan inisialisasi deterministik.
// weightStorage opsional memasok storage skeleton bobot (nil = alokasi
// dan inisialisasi normal).
func NewLMHead(name string, inDim, outDim int64, elementType dtype.DType, rng *rand.Rand, weightStorage storage.Storage) (*LMHead, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	if inDim <= 0 || outDim <= 0 {
		_ = base.Close()
		return nil, fmt.Errorf("%w: LM head dims must be positive", errs.ErrInvalidShape)
	}
	linear, err := nn.NewLinear("linear", nn.LinearConfig{In: inDim, Out: outDim, DType: elementType, Bias: false, RNG: rng, WeightStorage: weightStorage})
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterModule(linear); err != nil {
		_ = linear.Close()
		_ = base.Close()
		return nil, err
	}
	return &LMHead{ModuleBase: base, linear: linear, weight: linear.Weight, inDim: inDim, outDim: outDim}, nil
}

// Tied melaporkan apakah head berbagi parameter dengan embedding.
func (h *LMHead) Tied() bool { return h != nil && h.tied }

// OutputDim mengembalikan ukuran vocabulary keluaran head.
func (h *LMHead) OutputDim() int64 {
	if h == nil {
		return 0
	}
	return h.outDim
}

// ReplaceLinear mengganti proyeksi untied dengan projector lain
// berdimensi sama (mis. PackedLinear dari loader GGUF). Proyektor lama
// bertipe *nn.Linear ditutup; WeightParameter menjadi nil sesudahnya
// karena bobot packed bukan Parameter. Head tied tidak dapat diganti.
func (h *LMHead) ReplaceLinear(p Projector) error {
	if h == nil || h.tied || h.linear == nil || p == nil {
		return fmt.Errorf("%w: only an untied LM head with a linear projector can be replaced", errs.ErrInvalidArgument)
	}
	if p.InputDim() != h.inDim || p.OutputDim() != h.outDim {
		return fmt.Errorf("%w: replacement dims in=%d out=%d, want in=%d out=%d", errs.ErrInvalidShape, p.InputDim(), p.OutputDim(), h.inDim, h.outDim)
	}
	oldLinear, ok := h.linear.(nn.Module)
	if !ok {
		return fmt.Errorf("%w: current LM head projector is not a module", errs.ErrInvalidState)
	}
	replacement, ok := p.(nn.Module)
	if !ok {
		return fmt.Errorf("%w: replacement projector is not a module", errs.ErrInvalidArgument)
	}
	if err := h.ReplaceModule(oldLinear, replacement); err != nil {
		return err
	}
	old := h.linear
	h.linear = p
	h.weight = nil
	if lin, ok := old.(*nn.Linear); ok {
		_ = lin.Close()
	}
	return nil
}

// WeightParameter mengembalikan parameter weight efektif head. Pada mode
// tied ini pointer yang sama dengan embedding.Weight. Setelah
// ReplaceLinear dengan projector non-Parameter (packed), nil dikembalikan.
func (h *LMHead) WeightParameter() *nn.Parameter {
	if h == nil {
		return nil
	}
	return h.weight
}

// Forward menjalankan head pada input [batch, time, inDim] dan
// menghasilkan logits [batch, time, outDim].
func (h *LMHead) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if h == nil || h.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	dims, _, err := tensorDims(value)
	_ = value.Close()
	if err != nil {
		return nil, err
	}
	if len(dims) != 3 || dims[2] != h.inDim {
		return nil, fmt.Errorf("%w: LM head input %v, want [batch, time, %d]", errs.ErrInvalidShape, dims, h.inDim)
	}
	batch, length := dims[0], dims[1]
	flat, err := nn.Reshape(ctx, input, batch*length, h.inDim)
	if err != nil {
		return nil, err
	}
	var projected *autograd.Variable
	if h.linear != nil {
		projected, err = h.linear.Forward(ctx, flat)
	} else if fastVariable, handled, ferr := h.tiedFastPath(ctx, input, batch, length); handled {
		// Jalur cepat tied (T48.4): projected sudah rank-2
		// [batch*length, outDim]; reshape akhir di bawah berlaku
		// sama seperti cabang lain.
		projected, err = fastVariable, ferr
	} else {
		weightVar, werr := ctx.Variable(h.weight)
		if werr != nil {
			return nil, werr
		}
		transposed, terr := nn.Transpose(ctx, weightVar, 1, 0)
		if terr != nil {
			return nil, terr
		}
		projected, err = nn.MatMul(ctx, flat, transposed)
	}
	if err != nil {
		return nil, err
	}
	return nn.Reshape(ctx, projected, batch, length, h.outDim)
}
