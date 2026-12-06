package transformer

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// LMHead adalah output head linear ke vocabulary. Mode tied berbagi
// *nn.Parameter yang sama dengan token embedding (parameter tidak
// didaftarkan ulang pada modul ini, sehingga muatannya hanya muncul satu
// kali pada Parameters()/StateDict model sebagai embedding.weight);
// mode untied memiliki nn.Linear sendiri yang terdaftar sebagai anak
// "linear".
type LMHead struct {
	*nn.ModuleBase
	linear *nn.Linear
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
func NewLMHead(name string, inDim, outDim int64, elementType dtype.DType, rng *rand.Rand) (*LMHead, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	if inDim <= 0 || outDim <= 0 {
		_ = base.Close()
		return nil, fmt.Errorf("%w: LM head dims must be positive", errs.ErrInvalidShape)
	}
	linear, err := nn.NewLinear("linear", nn.LinearConfig{In: inDim, Out: outDim, DType: elementType, Bias: false, RNG: rng})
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

// WeightParameter mengembalikan parameter weight efektif head. Pada mode
// tied ini pointer yang sama dengan embedding.Weight.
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
