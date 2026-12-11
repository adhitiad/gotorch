package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// dequantizePerChannelInt8 mengonversi int8 ke float32 per channel (axis).
func dequantizePerChannelInt8(qvalues []int8, params QuantParams, dims []int64, fvalues []float32) error {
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
