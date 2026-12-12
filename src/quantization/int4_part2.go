package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// quantizePerBlockFloat64ToInt4 mengonversi float64 ke int4 per blok.
func quantizePerBlockFloat64ToInt4(values []float64, params QuantParams, dims []int64, qvalues []int8) error {
	if params.BlockSize <= 0 {
		return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, params.BlockSize)
	}
	numBlocks := blockedCeilBlocks(int64(len(values)), params.BlockSize)
	if int64(len(params.Scales)) != numBlocks || int64(len(params.ZeroPoints)) != numBlocks {
		return fmt.Errorf("%w: per_block scales/zero points count %d != blocks %d", errs.ErrInvalidArgument, len(params.Scales), numBlocks)
	}
	for b := int64(0); b < numBlocks; b++ {
		scale := params.Scales[b]
		zp := params.ZeroPoints[b]
		start := b * params.BlockSize
		end := start + params.BlockSize
		if end > int64(len(values)) {
			end = int64(len(values))
		}
		for i := start; i < end; i++ {
			qvalues[i] = quantizeFloat64ToInt4ScalarPolicy(values[i], scale, zp, params.Rounding)
		}
	}
	return nil
}

// dequantizePerChannelInt4ToFloat32 mengonversi int4 ke float32 per channel (axis).
func dequantizePerChannelInt4ToFloat32(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
	axis := params.Axis
	if axis < 0 || axis >= int64(len(dims)) {
		return fmt.Errorf("%w: per_channel axis %d out of range for %d dims", errs.ErrInvalidArgument, axis, len(dims))
	}
	numChannels := dims[axis]
	if int64(len(params.Scales)) != numChannels || int64(len(params.ZeroPoints)) != numChannels {
		return fmt.Errorf("%w: per_channel scales/zero points count %d != channels %d", errs.ErrInvalidArgument, len(params.Scales), numChannels)
	}
	outerSize := int64(1)
	for i := int64(0); i < axis; i++ {
		outerSize *= dims[i]
	}
	innerSize := int64(1)
	for i := axis + 1; i < int64(len(dims)); i++ {
		innerSize *= dims[i]
	}
	channelSize := innerSize

	for c := int64(0); c < numChannels; c++ {
		scale := params.Scales[c]
		zp := params.ZeroPoints[c]
		for o := int64(0); o < outerSize; o++ {
			base := (o*numChannels + c) * channelSize
			for i := int64(0); i < channelSize; i++ {
				fvalues[base+i] = float32((float64(qvalues[base+i]) - float64(zp)) * scale)
			}
		}
	}
	return nil
}

// dequantizePerBlockInt4ToFloat32 mengonversi int4 ke float32 per blok.
func dequantizePerBlockInt4ToFloat32(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
	if params.BlockSize <= 0 {
		return fmt.Errorf("%w: per_block block size must be positive, got %d", errs.ErrInvalidArgument, params.BlockSize)
	}
	numBlocks := blockedCeilBlocks(int64(len(qvalues)), params.BlockSize)
	if int64(len(params.Scales)) != numBlocks || int64(len(params.ZeroPoints)) != numBlocks {
		return fmt.Errorf("%w: per_block scales/zero points count %d != blocks %d", errs.ErrInvalidArgument, len(params.Scales), numBlocks)
	}
	for b := int64(0); b < numBlocks; b++ {
		scale := params.Scales[b]
		zp := params.ZeroPoints[b]
		start := b * params.BlockSize
		end := start + params.BlockSize
		if end > int64(len(qvalues)) {
			end = int64(len(qvalues))
		}
		for i := start; i < end; i++ {
			fvalues[i] = float32((float64(qvalues[i]) - float64(zp)) * scale)
		}
	}
	return nil
}
