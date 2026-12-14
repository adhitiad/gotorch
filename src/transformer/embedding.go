package transformer

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TokenEmbedding memetakan token int64 menjadi vektor berdimensi Dim.
type TokenEmbedding struct {
	*nn.ModuleBase
	Weight *nn.Parameter
	Dim    int64
}

// NewTokenEmbedding membuat embedding dengan inisialisasi normal deterministik.
// Bila skeleton true, tabel bobot memakai storage malas tanpa alokasi
// dan tanpa RNG-fill (pemakai wajib menimpa/melasang nilai lain sebelum
// inferensi, mis. loader GGUF).
func NewTokenEmbedding(name string, vocabulary, dimension int64, elementType dtype.DType, rng *rand.Rand, skeleton bool) (*TokenEmbedding, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	if vocabulary <= 0 || dimension <= 0 || rng == nil {
		_ = base.Close()
		return nil, errs.ErrInvalidArgument
	}
	elementType = resolveDType(elementType)
	var value *tensor.Tensor
	if skeleton {
		value, err = tensor.NewTensorWithAllocator(skeletonAllocator{}, elementType, vocabulary, dimension)
		if err != nil {
			_ = base.Close()
			return nil, err
		}
	} else {
		value, err = tensor.NewTensor(elementType, vocabulary, dimension)
		if err != nil {
			_ = base.Close()
			return nil, err
		}
		values := make([]float64, int(vocabulary*dimension))
		scale := 1 / math.Sqrt(float64(dimension))
		for index := range values {
			values[index] = rng.NormFloat64() * scale
		}
		if elementType == dtype.Float32 {
			converted := make([]float32, len(values))
			for index, item := range values {
				converted[index] = float32(item)
			}
			err = tensor.Write(value, converted)
		} else {
			err = tensor.Write(value, values)
		}
		if err != nil {
			_ = value.Close()
			_ = base.Close()
			return nil, err
		}
	}
	parameter, err := nn.NewParameter("weight", value, true)
	_ = value.Close()
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterParameter("weight", parameter); err != nil {
		_ = parameter.Close()
		_ = base.Close()
		return nil, err
	}
	return &TokenEmbedding{ModuleBase: base, Weight: parameter, Dim: dimension}, nil
}

// Forward menerima token [batch, time] dan menghasilkan [batch, time, dim].
// Pada context borrowed-leaves (inferensi) modul memakai jalur cepat
// T48.4 yang mengumpulkan baris langsung dari tabel pinjaman; lihat
// embedding_fastpath.go.
func (e *TokenEmbedding) Forward(ctx *nn.Context, tokens *autograd.Variable) (*autograd.Variable, error) {
	if e == nil || e.ModuleBase == nil {
		return nil, errs.ErrInvalidArgument
	}
	if variable, handled, err := e.embeddingFastPath(ctx, tokens); handled {
		return variable, err
	}
	tokenTensor, err := tokens.Value()
	if err != nil {
		return nil, err
	}
	defer tokenTensor.Close()
	dims, tokenType, err := tensorDims(tokenTensor)
	if err != nil {
		return nil, err
	}
	if len(dims) != 2 || tokenType != dtype.Int64 {
		return nil, fmt.Errorf("%w: tokens must be int64 [batch, time]", errs.ErrInvalidShape)
	}
	batch, length := dims[0], dims[1]
	// nn.Reshape hanya menerima tensor float, sehingga indeks int64 diratakan
	// langsung sebagai variabel leaf tanpa operasi diferensial.
	indices, err := tensor.Read[int64](tokenTensor)
	if err != nil {
		return nil, err
	}
	flatTensor, err := ctx.NewTensor(dtype.Int64, batch*length)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(flatTensor, indices); err != nil {
		_ = flatTensor.Close()
		return nil, err
	}
	flat, err := variableFromTensor(ctx, flatTensor, false)
	if err != nil {
		return nil, err
	}
	weight, err := ctx.Variable(e.Weight)
	if err != nil {
		return nil, err
	}
	embedded, err := nn.Embedding(ctx, weight, flat)
	if err != nil {
		return nil, err
	}
	return nn.Reshape(ctx, embedded, batch, length, e.Dim)
}

// RotaryEmbedding menyimpan tabel cos/sinus untuk RoPE dan menghitung potongannya per langkah.
type RotaryEmbedding struct {
	*nn.ModuleBase
	Cosine    *nn.Buffer
	Sine      *nn.Buffer
	MaxLength int64
	HeadDim   int64
	Base      float64
}

// NewRotaryEmbedding membuat tabel RoPE untuk panjang maksimum yang ditentukan.
func NewRotaryEmbedding(name string, maxLength, headDim int64, elementType dtype.DType, base float64) (*RotaryEmbedding, error) {
	baseModule, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	if maxLength <= 0 || headDim <= 0 || headDim%2 != 0 {
		_ = baseModule.Close()
		return nil, fmt.Errorf("%w: RoPE needs positive even head dimension", errs.ErrInvalidShape)
	}
	if base <= 0 {
		base = 10000
	}
	elementType = resolveDType(elementType)
	pairs := headDim / 2
	if maxLength > math.MaxInt64/pairs {
		_ = baseModule.Close()
		return nil, fmt.Errorf("%w: RoPE table %d x %d overflows", errs.ErrShapeOverflow, maxLength, pairs)
	}
	// Dua tabel float64 (cosine+sine) tidak boleh melampaui batas
	// alokasi runtime Go (2^48 byte); di atas itu makeslice panic
	// alih-alih mengembalikan error.
	if maxLength > ((1<<48)/16)/pairs {
		_ = baseModule.Close()
		return nil, fmt.Errorf("%w: RoPE table %d x %d exceeds allocation limit", errs.ErrShapeOverflow, maxLength, pairs)
	}
	cosineValues := make([]float64, int(maxLength*pairs))
	sineValues := make([]float64, len(cosineValues))
	// Rotasi berulang per pasangan frekuensi: satu trig per pasangan
	// (bukan per elemen). Akumulasi galat rotasi sepanjang maxLength
	// langkah tetap jauh di bawah presisi float32 tabel akhir.
	for pair := int64(0); pair < pairs; pair++ {
		exponent := float64(2*pair) / float64(headDim)
		step := 1 / math.Pow(base, exponent)
		cosStep, sinStep := math.Cos(step), math.Sin(step)
		c, s := 1.0, 0.0
		for position := int64(0); position < maxLength; position++ {
			index := int(position*pairs + pair)
			cosineValues[index] = c
			sineValues[index] = s
			nextC := c*cosStep - s*sinStep
			s = s*cosStep + c*sinStep
			c = nextC
		}
	}
	cosineTensor, err := floatTensor(elementType, []int64{maxLength, pairs}, cosineValues)
	if err != nil {
		_ = baseModule.Close()
		return nil, err
	}
	cosine, err := nn.NewBuffer("cosine", cosineTensor, true)
	_ = cosineTensor.Close()
	if err != nil {
		_ = baseModule.Close()
		return nil, err
	}
	if err := baseModule.RegisterBuffer("cosine", cosine); err != nil {
		_ = cosine.Close()
		_ = baseModule.Close()
		return nil, err
	}
	sineTensor, err := floatTensor(elementType, []int64{maxLength, pairs}, sineValues)
	if err != nil {
		_ = baseModule.Close()
		return nil, err
	}
	sine, err := nn.NewBuffer("sine", sineTensor, true)
	_ = sineTensor.Close()
	if err != nil {
		_ = baseModule.Close()
		return nil, err
	}
	if err := baseModule.RegisterBuffer("sine", sine); err != nil {
		_ = sine.Close()
		_ = baseModule.Close()
		return nil, err
	}
	return &RotaryEmbedding{
		ModuleBase: baseModule,
		Cosine:     cosine,
		Sine:       sine,
		MaxLength:  maxLength,
		HeadDim:    headDim,
		Base:       base,
	}, nil
}

// Forward menerapkan RoPE pada tensor [batch, heads, time, headDim].
func (r *RotaryEmbedding) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	return r.forwardWithOffset(ctx, input, 0)
}

// LearnedPositionEmbedding adalah tabel posisi terpelajar [maxLength, dim]
// yang dijumlahkan ke representasi token per posisi.
type LearnedPositionEmbedding struct {
	*nn.ModuleBase
	Weight    *nn.Parameter
	MaxLength int64
	Dim       int64
}

// NewLearnedPositionEmbedding membuat tabel posisi dengan inisialisasi
// normal deterministik dari rng yang diberikan.
func NewLearnedPositionEmbedding(name string, maxLength, dimension int64, elementType dtype.DType, rng *rand.Rand) (*LearnedPositionEmbedding, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	if maxLength <= 0 || dimension <= 0 || rng == nil {
		_ = base.Close()
		return nil, errs.ErrInvalidArgument
	}
	elementType = resolveDType(elementType)
	value, err := tensor.NewTensor(elementType, maxLength, dimension)
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	values := make([]float64, int(maxLength*dimension))
	scale := 1 / math.Sqrt(float64(dimension))
	for index := range values {
		values[index] = rng.NormFloat64() * scale
	}
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for index, item := range values {
			converted[index] = float32(item)
		}
		err = tensor.Write(value, converted)
	} else {
		err = tensor.Write(value, values)
	}
	if err != nil {
		_ = value.Close()
		_ = base.Close()
		return nil, err
	}
	parameter, err := nn.NewParameter("weight", value, true)
	_ = value.Close()
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterParameter("weight", parameter); err != nil {
		_ = parameter.Close()
		_ = base.Close()
		return nil, err
	}
	return &LearnedPositionEmbedding{ModuleBase: base, Weight: parameter, MaxLength: maxLength, Dim: dimension}, nil
}

// Forward menambahkan vektor posisi terpelajar ke input [batch, time, dim].
func (e *LearnedPositionEmbedding) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	return e.forwardWithOffset(ctx, input, 0)
}
