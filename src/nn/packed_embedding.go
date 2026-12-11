package nn

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// PackedEmbeddingConfig mengonfigurasi lookup embedding dari bobot
// packed GGML tanpa materialisasi tabel dense penuh.
type PackedEmbeddingConfig struct {
	Vocab  int64
	Dim    int64
	Type   compute.PackedGGMLType
	Packed []byte
	DType  dtype.DType // dtype output; kosong berarti Float32
}

// PackedEmbedding adalah lookup token embedding di atas baris packed
// GGML: hanya baris token yang diminta yang didekode. Modul ini
// inference-only seperti PackedLinear (output leaf di tape, tanpa
// gradien bobot). Embedding pad index khusus tidak didukung — baris
// diteruskan apa adanya seperti lookup dense biasa.
type PackedEmbedding struct {
	*ModuleBase
	vocab      int64
	dim        int64
	packedType compute.PackedGGMLType
	packed     []byte
	outDType   dtype.DType
	rowBytes   int64
}

// NewPackedEmbedding membuat embedding packed dari byte terformat yang
// panjangnya harus persis PackedRowBytes(Type,Dim)*Vocab.
func NewPackedEmbedding(name string, config PackedEmbeddingConfig) (*PackedEmbedding, error) {
	if err := validateName(name); err != nil {
		return nil, err
	}
	if config.Vocab <= 0 || config.Dim <= 0 {
		return nil, fmt.Errorf("%w: packed embedding %q needs positive Vocab and Dim", errs.ErrInvalidShape, name)
	}
	rowBytes, err := compute.PackedRowBytes(config.Type, config.Dim)
	if err != nil {
		return nil, fmt.Errorf("packed embedding %q: %w", name, err)
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	if rowBytes > maxInt64/config.Vocab {
		return nil, fmt.Errorf("%w: packed embedding %q byte size overflow", errs.ErrShapeOverflow, name)
	}
	if int64(len(config.Packed)) != rowBytes*config.Vocab {
		return nil, fmt.Errorf("%w: packed embedding %q packed %d bytes, want %d", errs.ErrInvalidArgument, name, len(config.Packed), rowBytes*config.Vocab)
	}
	outDType := config.DType
	if outDType == dtype.Invalid {
		outDType = dtype.Float32
	}
	if outDType != dtype.Float32 && outDType != dtype.Float64 {
		return nil, fmt.Errorf("%w: packed embedding %q output dtype %s unsupported", errs.ErrUnsupportedDType, name, outDType)
	}
	base, err := NewModule(name)
	if err != nil {
		return nil, err
	}
	return &PackedEmbedding{
		ModuleBase: base,
		vocab:      config.Vocab,
		dim:        config.Dim,
		packedType: config.Type,
		packed:     append([]byte(nil), config.Packed...),
		outDType:   outDType,
		rowBytes:   rowBytes,
	}, nil
}

// VocabSize mengembalikan jumlah baris vocabulary.
func (e *PackedEmbedding) VocabSize() int64 {
	if e == nil {
		return 0
	}
	return e.vocab
}

// Dimension mengembalikan dimensi embedding per token.
func (e *PackedEmbedding) Dimension() int64 {
	if e == nil {
		return 0
	}
	return e.dim
}

// Forward menjalankan lookup pada token int64 [batch, time] dan
// menghasilkan tensor [batch, time, dim] sebagai leaf variable.
func (e *PackedEmbedding) Forward(ctx *Context, tokens *autograd.Variable) (*autograd.Variable, error) {
	if e == nil || e.ModuleBase == nil || ctx == nil || ctx.Tape == nil || tokens == nil {
		return nil, errs.ErrInvalidArgument
	}
	if e.IsClosed() {
		return nil, fmt.Errorf("%w: packed embedding %q is closed", errs.ErrInvalidState, e.Name())
	}
	tokenValue, err := tokens.Value()
	if err != nil {
		return nil, err
	}
	meta, err := tokenValue.Metadata()
	_ = tokenValue.Close()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 || meta.DType() != dtype.Int64 {
		return nil, fmt.Errorf("%w: packed embedding tokens must be int64 [batch, time]", errs.ErrInvalidShape)
	}
	indices, err := variableIntData(tokens)
	if err != nil {
		return nil, err
	}
	batch, length := dims[0], dims[1]
	outValues := make([]float64, 0, int(batch*length*e.dim))
	rb := int(e.rowBytes)
	for _, id := range indices {
		if id < 0 || id >= e.vocab {
			return nil, fmt.Errorf("%w: token ID %d out of vocabulary range [0,%d)", errs.ErrOutOfBounds, id, e.vocab)
		}
		rowStart := int(id) * rb
		rowValues, err := compute.DecodePackedRow(e.packedType, e.packed[rowStart:rowStart+rb], int(e.dim))
		if err != nil {
			return nil, fmt.Errorf("packed embedding %q: %w", e.Name(), err)
		}
		for _, value := range rowValues {
			outValues = append(outValues, float64(value))
		}
	}
	outputData := tensorData{values: outValues, dtype: e.outDType, dims: []int64{batch, length, e.dim}}
	outTensor, err := outputData.tensor()
	if err != nil {
		return nil, err
	}
	variable, err := ctx.Tape.NewVariable(outTensor, false)
	_ = outTensor.Close()
	if err != nil {
		return nil, err
	}
	return variable, nil
}
