// Package interop menyediakan QOperator ONNX yang dipilih untuk TASK_14
// (P18). File ini mengimplementasikan DynamicQuantizeLinear,
// MatMulInteger, dan QLinearAdd dalam Go murni setelah perilaku QDQ
// ditetapkan (onnx_qdq.go). Setiap operator didokumentasikan secara
// independen di registry (onnx_registry.go) dan divalidasi terhadap
// subset yang dideklarasikan di sana.
//
// Tidak ada runtime ONNX eksternal yang dipanggil.
package interop

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// qopReadIntValues membaca tensor int8/uint8 sebagai []int64.
func qopReadIntValues(t *tensor.Tensor, label string) ([]int64, dtype.DType, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, err
	}
	switch meta.DType() {
	case dtype.Int8:
		raw, err := tensor.Read[int8](t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		values := make([]int64, len(raw))
		for i, v := range raw {
			values[i] = int64(v)
		}
		return values, dtype.Int8, nil
	case dtype.Uint8:
		raw, err := tensor.Read[uint8](t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		values := make([]int64, len(raw))
		for i, v := range raw {
			values[i] = int64(v)
		}
		return values, dtype.Uint8, nil
	default:
		return nil, dtype.Invalid, fmt.Errorf("%w: %s dtype %s harus int8 atau uint8", errs.ErrUnsupportedDType, label, meta.DType())
	}
}

// qopScalarFloat32 membaca skalar float32.
func qopScalarFloat32(t *tensor.Tensor, label string) (float32, error) {
	values, err := tensor.Read[float32](t)
	if err != nil {
		return 0, err
	}
	if len(values) != 1 {
		return 0, fmt.Errorf("%w: %s harus skalar, dapat %d elemen", errs.ErrInvalidArgument, label, len(values))
	}
	return values[0], nil
}

// qopScalarInt64 membaca skalar titik nol int8/uint8 sebagai int64.
func qopScalarInt64(t *tensor.Tensor, label string) (int64, error) {
	values, _, err := qopReadIntValues(t, label)
	if err != nil {
		return 0, err
	}
	if len(values) != 1 {
		return 0, fmt.Errorf("%w: %s harus skalar, dapat %d elemen", errs.ErrInvalidArgument, label, len(values))
	}
	return values[0], nil
}

func qopSaturate(q int64, dt dtype.DType) int64 {
	switch dt {
	case dtype.Int8:
		if q < -128 {
			return -128
		}
		if q > 127 {
			return 127
		}
	case dtype.Uint8:
		if q < 0 {
			return 0
		}
		if q > 255 {
			return 255
		}
	}
	return q
}

// qopBroadcastIndex memetakan indeks flat output broadcast ke indeks flat
// input yang disejajarkan kanan. Input skalar selalu memetakan ke 0.
func qopBroadcastIndex(outFlat int, outDims, inDims []int64) int {
	if len(inDims) == 0 {
		return 0
	}
	coords := make([]int, len(outDims))
	rem := outFlat
	for d := len(outDims) - 1; d >= 0; d-- {
		size := int(outDims[d])
		coords[d] = rem % size
		rem /= size
	}
	offset := len(outDims) - len(inDims)
	inFlat := 0
	for d := 0; d < len(inDims); d++ {
		coord := coords[offset+d]
		if inDims[d] == 1 {
			coord = 0
		}
		inFlat = inFlat*int(inDims[d]) + coord
	}
	return inFlat
}

// executeDynamicQuantizeLinear mengeksekusi DynamicQuantizeLinear (opset 10):
// kuantisasi per-tensor float32 ke uint8 dengan skala dan titik nol yang
// dihitung dari rentang input. Output: [y uint8, y_scale float32 skalar,
// y_zero_point uint8 skalar].
func (e *ONNXExecutor) executeDynamicQuantizeLinear(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) < 1 || inputs[0] == nil {
		return fmt.Errorf("%w: DynamicQuantizeLinear membutuhkan input x", errs.ErrInvalidArgument)
	}
	if len(node.Outputs) < 3 {
		return fmt.Errorf("%w: DynamicQuantizeLinear membutuhkan 3 output (y, y_scale, y_zero_point)", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	x := inputs[0]
	xMeta, err := x.Metadata()
	if err != nil {
		return err
	}
	if xMeta.DType() != dtype.Float32 {
		return fmt.Errorf("%w: DynamicQuantizeLinear input x harus float32, dapat %s", errs.ErrUnsupportedDType, xMeta.DType())
	}
	values, err := tensor.Read[float32](x)
	if err != nil {
		return err
	}

	// Hitung skala dan titik nol dari rentang (fallback skala 1 bila konstan
	// atau kosong agar dekuantisai tetap bermakna).
	scale := float32(1)
	var zp int64
	if len(values) > 0 {
		minV, maxV := values[0], values[0]
		for _, v := range values[1:] {
			if v < minV {
				minV = v
			}
			if v > maxV {
				maxV = v
			}
		}
		if maxV > minV {
			scale = (maxV - minV) / 255
		}
		zp = int64(math.Round(float64(-minV) / float64(scale)))
		zp = qopSaturate(zp, dtype.Uint8)
	}

	outValues := make([]uint8, len(values))
	for i, v := range values {
		q := int64(math.Round(float64(v)/float64(scale))) + zp
		outValues[i] = uint8(qopSaturate(q, dtype.Uint8))
	}

	xDims := xMeta.Shape().Dims()
	out, err := e.allocateNamedOutput(node.Outputs[0], dtype.Uint8, xDims)
	if err != nil {
		return err
	}
	if err := tensor.Write(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out

	scaleOut, err := e.allocateNamedOutput(node.Outputs[1], dtype.Float32, nil)
	if err != nil {
		return err
	}
	if err := tensor.Write(scaleOut, []float32{scale}); err != nil {
		return err
	}
	e.values[node.Outputs[1]] = scaleOut

	zpOut, err := e.allocateNamedOutput(node.Outputs[2], dtype.Uint8, nil)
	if err != nil {
		return err
	}
	if err := tensor.Write(zpOut, []uint8{uint8(zp)}); err != nil {
		return err
	}
	e.values[node.Outputs[2]] = zpOut
	return nil
}

// executeMatMulInteger mengeksekusi MatMulInteger (opset 10): perkalian
// matriks int8 rank-2 dengan titik nol skalar opsional, akumulasi int64
// dan pemeriksaan overflow int32. Output int32 [M,N].
func (e *ONNXExecutor) executeMatMulInteger(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: MatMulInteger membutuhkan input A dan B", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	aValues, aType, err := qopReadIntValues(inputs[0], "MatMulInteger input A")
	if err != nil {
		return err
	}
	if aType != dtype.Int8 {
		return fmt.Errorf("%w: MatMulInteger input A harus int8, dapat %s", errs.ErrUnsupportedDType, aType)
	}
	bValues, bType, err := qopReadIntValues(inputs[1], "MatMulInteger input B")
	if err != nil {
		return err
	}
	if bType != dtype.Int8 {
		return fmt.Errorf("%w: MatMulInteger input B harus int8, dapat %s", errs.ErrUnsupportedDType, bType)
	}

	var aZP, bZP int64
	if len(inputs) >= 3 && inputs[2] != nil {
		aZP, err = qopScalarInt64(inputs[2], "MatMulInteger a_zero_point")
		if err != nil {
			return err
		}
	}
	if len(inputs) >= 4 && inputs[3] != nil {
		bZP, err = qopScalarInt64(inputs[3], "MatMulInteger b_zero_point")
		if err != nil {
			return err
		}
	}

	aMeta, err := inputs[0].Metadata()
	if err != nil {
		return err
	}
	bMeta, err := inputs[1].Metadata()
	if err != nil {
		return err
	}
	aDims := aMeta.Shape().Dims()
	bDims := bMeta.Shape().Dims()
	if len(aDims) != 2 || len(bDims) != 2 {
		return fmt.Errorf("%w: MatMulInteger hanya mendukung input rank-2", errs.ErrInvalidArgument)
	}
	if aDims[1] != bDims[0] {
		return fmt.Errorf("%w: MatMulInteger dimensi tidak cocok: %d vs %d", errs.ErrInvalidArgument, aDims[1], bDims[0])
	}
	m, k, n := int(aDims[0]), int(aDims[1]), int(bDims[1])

	outValues := make([]int32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var acc int64
			for p := 0; p < k; p++ {
				acc += (aValues[i*k+p] - aZP) * (bValues[p*n+j] - bZP)
			}
			if acc < math.MinInt32 || acc > math.MaxInt32 {
				return fmt.Errorf("%w: MatMulInteger akumulator %d di luar rentang int32 pada [%d,%d]", errs.ErrInvalidArgument, acc, i, j)
			}
			outValues[i*n+j] = int32(acc)
		}
	}

	out, err := e.allocateNamedOutput(node.Outputs[0], dtype.Int32, []int64{int64(m), int64(n)})
	if err != nil {
		return err
	}
	if err := tensor.Write(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out
	return nil
}

// executeQLinearAdd mengeksekusi QLinearAdd (opset 10): penjumlahan dua
// tensor terkuantisasi yang didekuantisai, dijumlahkan, lalu dikuantisasi
// ulang. Skala wajib skalar float32; titik nol opsional skalar. Skala
// output default adalah a_scale + b_scale bila tidak dinyatakan.
func (e *ONNXExecutor) executeQLinearAdd(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) < 4 || inputs[0] == nil || inputs[1] == nil || inputs[2] == nil || inputs[3] == nil {
		return fmt.Errorf("%w: QLinearAdd membutuhkan input A, B, a_scale, dan b_scale", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	aValues, aType, err := qopReadIntValues(inputs[0], "QLinearAdd input A")
	if err != nil {
		return err
	}
	bValues, bType, err := qopReadIntValues(inputs[1], "QLinearAdd input B")
	if err != nil {
		return err
	}
	if aType != bType {
		return fmt.Errorf("%w: QLinearAdd input A dtype %s dan B dtype %s harus sama", errs.ErrInvalidArgument, aType, bType)
	}
	aScale, err := qopScalarFloat32(inputs[2], "QLinearAdd a_scale")
	if err != nil {
		return err
	}
	bScale, err := qopScalarFloat32(inputs[3], "QLinearAdd b_scale")
	if err != nil {
		return err
	}
	if aScale == 0 || bScale == 0 {
		return fmt.Errorf("%w: QLinearAdd a_scale dan b_scale harus non-nol", errs.ErrInvalidArgument)
	}

	var aZP, bZP, cZP int64
	outDtype := aType
	if len(inputs) >= 5 && inputs[4] != nil {
		aZP, err = qopScalarInt64(inputs[4], "QLinearAdd a_zero_point")
		if err != nil {
			return err
		}
	}
	if len(inputs) >= 6 && inputs[5] != nil {
		bZP, err = qopScalarInt64(inputs[5], "QLinearAdd b_zero_point")
		if err != nil {
			return err
		}
	}
	cScale := aScale + bScale
	if len(inputs) >= 7 && inputs[6] != nil {
		cScale, err = qopScalarFloat32(inputs[6], "QLinearAdd c_scale")
		if err != nil {
			return err
		}
	}
	if cScale == 0 {
		return fmt.Errorf("%w: QLinearAdd c_scale harus non-nol", errs.ErrInvalidArgument)
	}
	if len(inputs) >= 8 && inputs[7] != nil {
		cZP, err = qopScalarInt64(inputs[7], "QLinearAdd c_zero_point")
		if err != nil {
			return err
		}
		zpMeta, err := inputs[7].Metadata()
		if err != nil {
			return err
		}
		outDtype = zpMeta.DType()
	}

	aMeta, err := inputs[0].Metadata()
	if err != nil {
		return err
	}
	bMeta, err := inputs[1].Metadata()
	if err != nil {
		return err
	}
	aDims := aMeta.Shape().Dims()
	bDims := bMeta.Shape().Dims()
	aShape, err := shape.New(aDims...)
	if err != nil {
		return err
	}
	bShape, err := shape.New(bDims...)
	if err != nil {
		return err
	}
	outShape, err := tensor.BroadcastShapes(aShape, bShape)
	if err != nil {
		return err
	}
	outDims := outShape.Dims()
	outNumel := 1
	for _, d := range outDims {
		outNumel *= int(d)
	}

	outIntValues := make([]int64, 0, outNumel)
	for i := 0; i < outNumel; i++ {
		aIdx := qopBroadcastIndex(i, outDims, aDims)
		bIdx := qopBroadcastIndex(i, outDims, bDims)
		sum := float64(aValues[aIdx]-aZP)*float64(aScale) + float64(bValues[bIdx]-bZP)*float64(bScale)
		q := int64(math.Round(sum/float64(cScale))) + cZP
		outIntValues = append(outIntValues, qopSaturate(q, outDtype))
	}

	out, err := e.allocateNamedOutput(node.Outputs[0], outDtype, outDims)
	if err != nil {
		return err
	}
	switch outDtype {
	case dtype.Int8:
		values := make([]int8, len(outIntValues))
		for i, v := range outIntValues {
			values[i] = int8(v)
		}
		if err := tensor.Write(out, values); err != nil {
			return err
		}
	case dtype.Uint8:
		values := make([]uint8, len(outIntValues))
		for i, v := range outIntValues {
			values[i] = uint8(v)
		}
		if err := tensor.Write(out, values); err != nil {
			return err
		}
	default:
		return fmt.Errorf("%w: QLinearAdd output dtype %s", errs.ErrUnsupportedDType, outDtype)
	}
	e.values[node.Outputs[0]] = out
	return nil
}
