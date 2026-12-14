package transformer

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Jalur cepat inferensi LM head tied (TASK_48 T48.4 lanjutan T48.5).
//
// Profil decode SmolLM2 menempatkan LMHead tied sebagai konsumen
// terbesar jalur KV: cabang tied lama menjalankan
// nn.Transpose(weightVar) + nn.MatMul lewat tape pada setiap
// langkah — menyalin dan mengonversi seluruh tabel embedding
// [vocab, in] ke float64 tertranspos per token, melewati jalur
// cepat Linear yang berlaku untuk semua proyeksi lain. Jalur ini
// mengeksekusi matmul yang sama lewat compute registry atas view
// tertranspos storage bobot pinjaman (tanpa salinan), persis pola
// linearFastPath di paket nn.
//
// Gerbang dan kontrak sama dengan jalur cepat Linear: hanya aktif
// pada context borrowed-leaves (leaf output tanpa node backward),
// bobot dan input contiguous float32/float64 berbentuk valid;
// syarat mana pun yang tidak terpenuhi mengembalikan
// handled=false agar pemanggil memakai jalur tied lama termasuk
// error kanonisnya. Numerik: akumulasi float64 menaik pada kernel
// scalar (bit-identical dengan jalur lama); pada build SIMD amd64
// kernel dot-product parsial dipakai dalam toleransi resmi matmul.
func (h *LMHead) tiedFastPath(ctx *nn.Context, input *autograd.Variable, batch, length int64) (*autograd.Variable, bool, error) {
	if !ctx.BorrowedLeaves() || !h.tied || h.linear != nil || h.weight == nil {
		return nil, false, nil
	}
	weight := h.weight.Value()
	if weight == nil {
		return nil, false, nil
	}
	weightMeta, err := weight.Metadata()
	if err != nil {
		return nil, false, nil
	}
	weightDims := weightMeta.Shape().Dims()
	if len(weightDims) != 2 || weightDims[0] != h.outDim || weightDims[1] != h.inDim {
		return nil, false, nil
	}
	weightDType := weightMeta.DType()
	if (weightDType != dtype.Float32 && weightDType != dtype.Float64) ||
		weightMeta.Layout() != tensor.LayoutContiguous {
		return nil, false, nil
	}
	inputValue, err := input.Value()
	if err != nil {
		return nil, false, nil
	}
	defer inputValue.Close()
	inputMeta, err := inputValue.Metadata()
	if err != nil {
		return nil, false, nil
	}
	inputDims := inputMeta.Shape().Dims()
	if len(inputDims) != 3 || inputDims[0] != batch || inputDims[1] != length || inputDims[2] != h.inDim ||
		inputMeta.DType() != weightDType ||
		inputMeta.Layout() != tensor.LayoutContiguous {
		return nil, false, nil
	}
	rows := batch * length
	if rows <= 0 {
		return nil, false, nil
	}

	// Gerbang lolos sejak titik ini: kegagalan dieksekusi dilaporkan
	// sebagai error, bukan fallback senyap.
	flatView, err := inputValue.Reshape(rows, h.inDim)
	if err != nil {
		return nil, true, err
	}
	defer flatView.Close()
	outTensor, err := tensor.NewTensor(weightDType, rows, h.outDim)
	if err != nil {
		return nil, true, err
	}
	closeOutOnErr := func(err error) (*autograd.Variable, bool, error) {
		_ = outTensor.Close()
		return nil, true, err
	}
	weightT, err := weight.Transpose()
	if err != nil {
		return closeOutOnErr(err)
	}
	defer weightT.Close()

	registry, err := ctx.ComputeRegistry()
	if err != nil {
		return closeOutOnErr(err)
	}
	inArg, err := lmHeadArgument(flatView)
	if err != nil {
		return closeOutOnErr(err)
	}
	wArg, err := lmHeadArgument(weightT)
	if err != nil {
		return closeOutOnErr(err)
	}
	outArg, err := lmHeadArgument(outTensor)
	if err != nil {
		return closeOutOnErr(err)
	}
	spec := compute.KernelSpec{Operation: compute.OpMatMul, DType: weightDType, Layout: tensor.LayoutContiguous}
	if err := registry.Execute(context.Background(), spec, compute.Invocation{
		Inputs:  []compute.Argument{inArg, wArg},
		Outputs: []compute.Argument{outArg},
	}); err != nil {
		return closeOutOnErr(fmt.Errorf("lm head tied jalur cepat T48.4: %w", err))
	}
	variable, err := variableFromTensor(ctx, outTensor, false)
	if err != nil {
		return nil, true, err
	}
	return variable, true, nil
}

// lmHeadArgument membangun compute.Argument pinjaman atas tensor
// (metadata + storage + offset). Tensor tidak ditutup oleh helper
// ini; kepemilikan tetap di pemanggil.
func lmHeadArgument(t *tensor.Tensor) (compute.Argument, error) {
	meta, err := t.Metadata()
	if err != nil {
		return compute.Argument{}, err
	}
	st, offset, err := t.Storage()
	if err != nil {
		return compute.Argument{}, err
	}
	return compute.Argument{Metadata: meta, Storage: st, Offset: offset}, nil
}
