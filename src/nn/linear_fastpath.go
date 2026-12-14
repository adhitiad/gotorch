package nn

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Jalur cepat inferensi Linear (TASK_48 T48.4).
//
// Profil CPU satu langkah KV decode SmolLM2 (GOMAXPROCS=1) menempatkan
// Linear.Forward sebagai konsumen dominan forward inkremental:
// kernel float64 lama menyalin bobot sebagai float32 (Value), lalu
// mengonversinya ke []float64 (readValues), lalu membuat salinan
// tertranspos []float64 (transpose2D) sebelum matmul skalar — sekitar
// 2,5 GB lalu lintas memori per token untuk model 135M, berbanding
// matmul float32 langsung di atas storage bobot pinjaman. Setup tape
// dan RegisterOperations tidak terukur berarti pada profil yang sama.
//
// Jalur ini hanya aktif pada context borrowed-leaves
// (NewContextWithBorrowedLeaves), yang kontraknya memang forward
// inferensi tanpa backward (lihat doc NewContextWithBorrowedLeaves).
// Pada context biasa perilaku Linear tidak berubah sama sekali,
// termasuk node backward-nya. Syarat aktivasi lain: input, bobot, dan
// bias semuanya contiguous float32/float64 dengan bentuk yang valid
// untuk Linear; bila satu syarat pun tidak terpenuhi, pemanggil jatuh
// ke jalur lama yang menghasilkan error kanonis yang sama.
//
// Numerik: bagian matmul bit-identical dengan jalur lama karena
// kernel compute T48.4 memakai urutan akumulasi float64 menaik atas k
// yang sama. Penambahan bias dilakukan sesudah pembulatan hasil
// matmul ke dtype output (jalur lama menambahkannya dalam float64
// sebelum pembulatan), sehingga selisih bias maksimum 1 ulp; toleransi
// matmul DefaultTolerance tetap terpenuhi dan gerbang paritas model
// TASK_48 (argmax + logit 0,05) tidak berubah.
// linearFastPath menjalankan satu syarat aktivasi di atas dan
// mengembalikan handled=false (tanpa error) bila syarat tidak
// terpenuhi agar pemanggil memakai jalur lama; handled=true dengan
// error bukan nil berarti gerbang sudah lolos dan eksekusi gagal —
// tidak ada fallback senyap setelah titik itu.
func (l *Linear) linearFastPath(ctx *Context, input *autograd.Variable) (*autograd.Variable, bool, error) {
	if !ctx.BorrowedLeaves() {
		return nil, false, nil
	}
	weight := l.Weight.Value()
	if weight == nil {
		return nil, false, nil
	}
	weightMeta, err := weight.Metadata()
	if err != nil {
		return nil, false, nil
	}
	weightDims := weightMeta.Shape().Dims()
	if len(weightDims) != 2 || weightDims[0] != l.Out || weightDims[1] != l.In {
		return nil, false, nil
	}
	weightDType := weightMeta.DType()
	if (weightDType != dtype.Float32 && weightDType != dtype.Float64) ||
		weightMeta.Layout() != tensor.LayoutContiguous {
		return nil, false, nil
	}
	var biasTensor *tensor.Tensor
	if l.useBias {
		biasTensor = l.Bias.Value()
		if biasTensor == nil {
			return nil, false, nil
		}
		biasMeta, err := biasTensor.Metadata()
		if err != nil {
			return nil, false, nil
		}
		biasDims := biasMeta.Shape().Dims()
		if len(biasDims) != 1 || biasDims[0] != l.Out ||
			biasMeta.DType() != weightDType ||
			biasMeta.Layout() != tensor.LayoutContiguous {
			return nil, false, nil
		}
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
	if len(inputDims) != 2 || inputDims[1] != l.In || inputDims[0] <= 0 ||
		inputMeta.DType() != weightDType ||
		inputMeta.Layout() != tensor.LayoutContiguous {
		return nil, false, nil
	}
	rows := inputDims[0]

	// Gerbang lolos sejak titik ini: kegagalan dieksekusi dilaporkan
	// sebagai error, bukan fallback.
	outTensor, err := tensor.NewTensor(weightDType, rows, l.Out)
	if err != nil {
		return nil, true, err
	}
	closeOutOnErr := func(err error) (*autograd.Variable, bool, error) {
		_ = outTensor.Close()
		return nil, true, err
	}
	// View tertranspos [in, out] atas storage bobot yang sama;
	// kernel compute membacanya sebagai baris [out, in] tanpa
	// materialisasi (TASK_48 T48.4). View ditutup setelah execute;
	// storage bobot tetap hidup lewat handle parameter.
	weightT, err := weight.Transpose()
	if err != nil {
		return closeOutOnErr(err)
	}
	defer weightT.Close()

	registry, err := ctx.ComputeRegistry()
	if err != nil {
		return closeOutOnErr(err)
	}
	inArg, err := tensorArgument(inputValue)
	if err != nil {
		return closeOutOnErr(err)
	}
	wArg, err := tensorArgument(weightT)
	if err != nil {
		return closeOutOnErr(err)
	}
	outArg, err := tensorArgument(outTensor)
	if err != nil {
		return closeOutOnErr(err)
	}
	spec := compute.KernelSpec{Operation: compute.OpMatMul, DType: weightDType, Layout: tensor.LayoutContiguous}
	if err := registry.Execute(context.Background(), spec, compute.Invocation{
		Inputs:  []compute.Argument{inArg, wArg},
		Outputs: []compute.Argument{outArg},
	}); err != nil {
		return closeOutOnErr(fmt.Errorf("linear %q jalur cepat T48.4: %w", l.Name(), err))
	}
	if l.useBias {
		if err := addBiasFloatDomain(outTensor, biasTensor, weightDType, int(l.Out)); err != nil {
			return closeOutOnErr(err)
		}
	}
	variable, err := ctx.Tape.NewVariableBorrowed(outTensor, false)
	_ = outTensor.Close()
	if err != nil {
		return nil, true, err
	}
	return variable, true, nil
}

// addBiasFloatDomain menambah bias per kolom dalam domain float64
// (selisih dari jalur lama maksimum 1 ulp setelah pembulatan hasil
// matmul; lihat komentar linearFastPath). out dan bias adalah tensor
// contiguous float32/float64 yang bentuknya sudah divalidasi pemanggil.
func addBiasFloatDomain(out, bias *tensor.Tensor, dt dtype.DType, cols int) error {
	switch dt {
	case dtype.Float32:
		values, err := tensor.Read[float32](out)
		if err != nil {
			return err
		}
		biasValues, err := tensor.Read[float32](bias)
		if err != nil {
			return err
		}
		if len(biasValues) != cols {
			return fmt.Errorf("%w: bias length %d, want %d", errs.ErrInvalidShape, len(biasValues), cols)
		}
		for i := range values {
			values[i] = float32(float64(values[i]) + float64(biasValues[i%cols]))
		}
		return tensor.Write(out, values)
	case dtype.Float64:
		values, err := tensor.Read[float64](out)
		if err != nil {
			return err
		}
		biasValues, err := tensor.Read[float64](bias)
		if err != nil {
			return err
		}
		if len(biasValues) != cols {
			return fmt.Errorf("%w: bias length %d, want %d", errs.ErrInvalidShape, len(biasValues), cols)
		}
		for i := range values {
			values[i] += biasValues[i%cols]
		}
		return tensor.Write(out, values)
	default:
		return fmt.Errorf("%w: linear fast path dtype %s unsupported", errs.ErrUnsupportedDType, dt)
	}
}
