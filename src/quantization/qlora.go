// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// QLoRALayer menggabungkan bobot base yang sudah dikuantisasi (frozen) dengan
// adapter LoRA yang bisa di-train. Forward:
//
//	output = dequantize(base_weight) @ x + (alpha / rank) * (B @ A @ x)
//
// Base weight disimpan sebagai int8 dengan QuantParams (per-tensor atau
// per-channel). Adapter A dan B adalah parameter float32 yang bisa di-update
// oleh optimizer. Base weight tetap frozen (tidak ada gradien).
type QLoRALayer struct {
	// BaseWeight adalah bobot base yang sudah dikuantisasi ke int8.
	BaseWeight *tensor.Tensor
	// BaseParams adalah parameter kuantisasi base weight.
	BaseParams QuantParams
	// BaseDims adalah dimensi base weight [out_features, in_features].
	BaseDims []int64

	// LoRAA adalah matriks A [rank, in_features] (trainable).
	LoRAA *tensor.Tensor
	// LoRAB adalah matriks B [out_features, rank] (trainable).
	LoRAB *tensor.Tensor
	// LoRARank adalah rank adapter.
	LoRARank int64
	// LoRAAlpha adalah skalar scaling adapter.
	LoRAAlpha float32
}

// NewQLoRALayer membentuk QLoRALayer baru. baseWeight harus sudah berupa
// tensor int2D yang dikuantisasi. loraA dan loraB adalah tensor float32 2D.
func NewQLoRALayer(
	baseWeight *tensor.Tensor,
	baseParams QuantParams,
	loraA *tensor.Tensor,
	loraB *tensor.Tensor,
	rank int64,
	alpha float32,
) (*QLoRALayer, error) {
	if baseWeight == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := baseParams.Validate(); err != nil {
		return nil, err
	}
	if loraA == nil || loraB == nil {
		return nil, errs.ErrInvalidArgument
	}
	if rank <= 0 {
		return nil, fmt.Errorf("%w: lora rank must be positive, got %d", errs.ErrInvalidArgument, rank)
	}
	if alpha <= 0 {
		return nil, fmt.Errorf("%w: lora alpha must be positive, got %g", errs.ErrInvalidArgument, alpha)
	}

	baseMeta, err := baseWeight.Metadata()
	if err != nil {
		return nil, err
	}
	if baseMeta.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: base weight must be int8, got %s", errs.ErrUnsupportedDType, baseMeta.DType())
	}
	baseDims := baseMeta.Shape().Dims()
	if len(baseDims) != 2 {
		return nil, fmt.Errorf("%w: base weight must be 2-D, got %d-D", errs.ErrInvalidShape, len(baseDims))
	}

	aMeta, err := loraA.Metadata()
	if err != nil {
		return nil, err
	}
	bMeta, err := loraB.Metadata()
	if err != nil {
		return nil, err
	}
	if aMeta.DType() != dtype.Float32 || bMeta.DType() != dtype.Float32 {
		return nil, fmt.Errorf("%w: LoRA matrices must be float32", errs.ErrUnsupportedDType)
	}
	aDims := aMeta.Shape().Dims()
	bDims := bMeta.Shape().Dims()
	if len(aDims) != 2 || len(bDims) != 2 {
		return nil, fmt.Errorf("%w: LoRA matrices must be 2-D", errs.ErrInvalidShape)
	}
	// A: [rank, in_features], B: [out_features, rank]
	if aDims[0] != rank || bDims[1] != rank {
		return nil, fmt.Errorf("%w: LoRA rank mismatch: A[0]=%d, B[1]=%d, rank=%d", errs.ErrInvalidArgument, aDims[0], bDims[1], rank)
	}
	if aDims[1] != baseDims[1] {
		return nil, fmt.Errorf("%w: LoRA A in_features %d != base in_features %d", errs.ErrInvalidArgument, aDims[1], baseDims[1])
	}
	if bDims[0] != baseDims[0] {
		return nil, fmt.Errorf("%w: LoRA B out_features %d != base out_features %d", errs.ErrInvalidArgument, bDims[0], baseDims[0])
	}

	return &QLoRALayer{
		BaseWeight: baseWeight,
		BaseParams: baseParams,
		BaseDims:   baseDims,
		LoRAA:      loraA,
		LoRAB:      loraB,
		LoRARank:   rank,
		LoRAAlpha:  alpha,
	}, nil
}

// Forward menghitung output = dequantize(base) @ x + (alpha/rank) * (B @ A @ x).
// x adalah tensor float32 [batch, in_features]. Output adalah float32
// [batch, out_features]. Implementasi sederhana (non-optimized) untuk
// demonstrasi; kernel teroptimasi bisa ditambahkan nanti.
func (l *QLoRALayer) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if l == nil {
		return nil, errs.ErrInvalidArgument
	}
	if x == nil {
		return nil, errs.ErrInvalidArgument
	}
	xMeta, err := x.Metadata()
	if err != nil {
		return nil, err
	}
	if xMeta.DType() != dtype.Float32 {
		return nil, fmt.Errorf("%w: input must be float32, got %s", errs.ErrUnsupportedDType, xMeta.DType())
	}
	xDims := xMeta.Shape().Dims()
	if len(xDims) != 2 {
		return nil, fmt.Errorf("%w: input must be 2-D [batch, in_features], got %d-D", errs.ErrInvalidShape, len(xDims))
	}
	batch := xDims[0]
	inFeat := xDims[1]
	if inFeat != l.BaseDims[1] {
		return nil, fmt.Errorf("%w: input in_features %d != base in_features %d", errs.ErrInvalidArgument, inFeat, l.BaseDims[1])
	}

	// Dequantisasi base weight ke float32.
	baseFloat, err := DequantizeInt8(l.BaseWeight, l.BaseParams)
	if err != nil {
		return nil, err
	}
	defer baseFloat.Close()
	baseValues, err := tensor.Read[float32](baseFloat)
	if err != nil {
		return nil, err
	}

	xValues, err := tensor.Read[float32](x)
	if err != nil {
		return nil, err
	}

	aValues, err := tensor.Read[float32](l.LoRAA)
	if err != nil {
		return nil, err
	}
	bValues, err := tensor.Read[float32](l.LoRAB)
	if err != nil {
		return nil, err
	}

	outFeat := l.BaseDims[0]
	rank := l.LoRARank
	scale := l.LoRAAlpha / float32(rank)

	outCount, err := checkedFloat32Count(batch, outFeat, "qlora forward")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)

	for bi := int64(0); bi < batch; bi++ {
		for o := int64(0); o < outFeat; o++ {
			// Base: sum_k base[o][k] * x[bi][k]
			var baseAcc float32
			for k := int64(0); k < inFeat; k++ {
				baseAcc += baseValues[o*inFeat+k] * xValues[bi*inFeat+k]
			}
			// LoRA: (alpha/rank) * sum_k B[o][k] * (sum_j A[k][j] * x[bi][j])
			var loraAcc float32
			for k := int64(0); k < rank; k++ {
				var aAcc float32
				for j := int64(0); j < inFeat; j++ {
					aAcc += aValues[k*inFeat+j] * xValues[bi*inFeat+j]
				}
				loraAcc += bValues[o*rank+k] * aAcc
			}
			out[bi*outFeat+o] = baseAcc + scale*loraAcc
		}
	}

	outTensor, err := tensor.NewTensor(dtype.Float32, batch, outFeat)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(outTensor, out); err != nil {
		outTensor.Close()
		return nil, err
	}
	return outTensor, nil
}

// BaseParamsCopy mengembalikan salinan parameter kuantisasi base.
func (l *QLoRALayer) BaseParamsCopy() QuantParams {
	p := l.BaseParams
	p.Scales = append([]float64(nil), p.Scales...)
	p.ZeroPoints = append([]int64(nil), p.ZeroPoints...)
	return p
}

// GetLoRAParameters mengembalikan parameter LoRA (A dan B) untuk optimizer.
func (l *QLoRALayer) GetLoRAParameters() ([]float32, []float32) {
	aValues, _ := tensor.Read[float32](l.LoRAA)
	bValues, _ := tensor.Read[float32](l.LoRAB)
	return aValues, bValues
}

// SetLoRAParameters memperbarui parameter LoRA dari float32 slice.
func (l *QLoRALayer) SetLoRAParameters(aValues, bValues []float32) error {
	if l == nil {
		return errs.ErrInvalidArgument
	}
	aMeta, err := l.LoRAA.Metadata()
	if err != nil {
		return err
	}
	aNumel, err := aMeta.Numel()
	if err != nil {
		return err
	}
	if int64(len(aValues)) != aNumel {
		return fmt.Errorf("%w: LoRA A length mismatch: got %d, want %d", errs.ErrInvalidArgument, len(aValues), aNumel)
	}
	bMeta, err := l.LoRAB.Metadata()
	if err != nil {
		return err
	}
	bNumel, err := bMeta.Numel()
	if err != nil {
		return err
	}
	if int64(len(bValues)) != bNumel {
		return fmt.Errorf("%w: LoRA B length mismatch: got %d, want %d", errs.ErrInvalidArgument, len(bValues), bNumel)
	}
	if err := tensor.Write(l.LoRAA, aValues); err != nil {
		return err
	}
	if err := tensor.Write(l.LoRAB, bValues); err != nil {
		return err
	}
	return nil
}
