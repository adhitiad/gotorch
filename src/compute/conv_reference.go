package compute

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

type convParams struct {
	stride   [2]int64
	padding  [2]int64
	dilation [2]int64
	groups   int64
}

func normalizeConvParams(spec KernelSpec) (convParams, bool) {
	params := convParams{stride: [2]int64{1, 1}, padding: [2]int64{0, 0}, dilation: [2]int64{1, 1}, groups: 1}
	pair := func(values []int, fallback [2]int64, min int64) ([2]int64, bool) {
		if len(values) == 0 {
			return fallback, true
		}
		if len(values) != 2 {
			return fallback, false
		}
		if int64(values[0]) < min || int64(values[1]) < min {
			return fallback, false
		}
		return [2]int64{int64(values[0]), int64(values[1])}, true
	}
	var ok bool
	if params.stride, ok = pair(spec.Stride, params.stride, 1); !ok {
		return params, false
	}
	if params.padding, ok = pair(spec.Padding, params.padding, 0); !ok {
		return params, false
	}
	if params.dilation, ok = pair(spec.Dilation, params.dilation, 1); !ok {
		return params, false
	}
	if spec.Groups != 0 {
		if spec.Groups < 1 {
			return params, false
		}
		params.groups = int64(spec.Groups)
	}
	return params, true
}

func convOutputDims(xDims, wDims []int64, params convParams) ([]int64, bool) {
	if len(xDims) != 4 || len(wDims) != 4 {
		return nil, false
	}
	if params.groups < 1 || xDims[1]%params.groups != 0 || wDims[1] < 1 || wDims[0]%params.groups != 0 {
		return nil, false
	}
	if wDims[1] > math.MaxInt64/params.groups {
		return nil, false
	}
	if xDims[1] != wDims[1]*params.groups {
		return nil, false
	}
	outH := convOutSize(xDims[2], wDims[2], params.stride[0], params.padding[0], params.dilation[0])
	outW := convOutSize(xDims[3], wDims[3], params.stride[1], params.padding[1], params.dilation[1])
	if outH < 1 || outW < 1 {
		return nil, false
	}
	return []int64{xDims[0], wDims[0], outH, outW}, true
}

func convOutSize(inSize, kernelSize, stride, padding, dilation int64) int64 {
	if padding > math.MaxInt64/2 {
		return 0
	}
	if dilation > 0 && kernelSize > 1 && kernelSize-1 > math.MaxInt64/dilation {
		return 0
	}
	effective := inSize + 2*padding - dilation*(kernelSize-1)
	if effective < 1 {
		return 0
	}
	return (effective-1)/stride + 1
}

func conv2DShapeOK(spec KernelSpec, call Invocation, outDims []int64) bool {
	params, ok := normalizeConvParams(spec)
	if !ok {
		return false
	}
	want, ok := convOutputDims(call.Inputs[0].Metadata.Shape().Dims(), call.Inputs[1].Metadata.Shape().Dims(), params)
	if !ok {
		return false
	}
	return equalDims(want, outDims)
}

// convStagedWithinLimit menjaga alokasi agregat jalur terstage conv
// (input + bobot + output sebagai []float64) tetap di bawah ambang yang
// sama dengan jalur staged lain. Tanpa guard ini, tiga tensor yang masing-
// masing tepat di bawah stagedMaxElements dapat mengalokasikan sekitar
// 1,5 GiB, yang bertentangan dengan tujuan ambang tersebut.
func convStagedWithinLimit(xCount, wCount, outCount int64) bool {
	if xCount < 0 || wCount < 0 || outCount < 0 {
		return false
	}
	if xCount > stagedMaxElements || wCount > stagedMaxElements {
		return false
	}
	return outCount <= stagedMaxElements-xCount-wCount
}

// executeConv2D menjalankan korelasi silang NCHW naive yang deterministik:
// akumulasi float64 dalam urutan (ic, kh, kw) yang sama untuk setiap elemen
// output. Bias bukan bagian kernel ini; tambahkan sebagai op add terpisah.
func (b *ReferenceCPUBackend) executeConv2D(ctx context.Context, spec KernelSpec, call Invocation, out Argument) error {
	params, ok := normalizeConvParams(spec)
	if !ok || !conv2DShapeOK(spec, call, out.Metadata.Shape().Dims()) {
		return errs.ErrInvalidArgument
	}
	xDims := call.Inputs[0].Metadata.Shape().Dims()
	wDims := call.Inputs[1].Metadata.Shape().Dims()
	outDims := out.Metadata.Shape().Dims()
	xStrides := call.Inputs[0].Metadata.Strides()
	wStrides := call.Inputs[1].Metadata.Strides()
	outStrides := out.Metadata.Strides()
	count, err := out.Metadata.Numel()
	if err != nil {
		return err
	}
	width := dtBytes(spec.DType)
	channelsPerGroup := wDims[1]
	outPerGroup := outDims[1] / params.groups
	// Jalur terstage contiguous (T28.3): materialisasi input dan bobot
	// sekali per panggilan lalu loop tap mengindeks slice row-major.
	// Urutan akumulasi per elemen output sama dengan jalur generik
	// (ic, kh, kw menaik), sehingga hasil bit-sama; kegagalan staging
	// jatuh kembali ke loop generik per elemen di bawah.
	xCount, xErr := call.Inputs[0].Metadata.Numel()
	wCount, wErr := call.Inputs[1].Metadata.Numel()
	stagedConvOK := false
	if xErr == nil && wErr == nil {
		stagedConvOK = convStagedWithinLimit(xCount, wCount, count)
	}
	if stagedConvOK &&
		call.Inputs[0].Metadata.Layout() == tensor.LayoutContiguous &&
		call.Inputs[1].Metadata.Layout() == tensor.LayoutContiguous &&
		out.Metadata.Layout() == tensor.LayoutContiguous {
		if xVals, okX := readStageFloats(call.Inputs[0], spec.DType); okX {
			if wVals, okW := readStageFloats(call.Inputs[1], spec.DType); okW {
				outVals := make([]float64, count)
				// Partisi per baris output (n, oc, ho), bukan per elemen:
				// dekomposisi koordinat dan icBase dihitung sekali per baris,
				// lalu loop wo di dalam. Urutan akumulasi per elemen tetap
				// (icg, kh, kw menaik) sehingga hasil bit-sama dengan jalur
				// generik dan staging lama.
				rows := outDims[0] * outDims[1] * outDims[2]
				stagedErr := b.parallelFor(ctx, rows, func(start, end int64) error {
					for row := start; row < end; row++ {
						if (row-start)&63 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						rem := row
						ho := rem % outDims[2]
						rem /= outDims[2]
						oc := rem % outDims[1]
						n := rem / outDims[1]
						icBase := (oc / outPerGroup) * channelsPerGroup
						outBase := row * outDims[3]
						for wo := int64(0); wo < outDims[3]; wo++ {
							acc := float64(0)
							for icg := int64(0); icg < channelsPerGroup; icg++ {
								ic := icBase + icg
								for kh := int64(0); kh < wDims[2]; kh++ {
									hi := ho*params.stride[0] - params.padding[0] + kh*params.dilation[0]
									if hi < 0 || hi >= xDims[2] {
										continue
									}
									xRow := ((n*xDims[1]+ic)*xDims[2] + hi) * xDims[3]
									wRow := ((oc*wDims[1]+icg)*wDims[2] + kh) * wDims[3]
									for kw := int64(0); kw < wDims[3]; kw++ {
										wi := wo*params.stride[1] - params.padding[1] + kw*params.dilation[1]
										if wi < 0 || wi >= xDims[3] {
											continue
										}
										acc += xVals[xRow+wi] * wVals[wRow+kw]
									}
								}
							}
							outVals[outBase+wo] = acc
						}
					}
					return nil
				})
				if stagedErr != nil {
					return stagedErr
				}
				return writeStageFloats(out, spec.DType, outVals)
			}
		}
	}
	if outputAliasesAnyInput(out, call.Inputs) {
		return fmt.Errorf("%w: in-place aliased conv output is not supported on the generic path; use a separate output storage", errs.ErrInvalidArgument)
	}
	return b.parallelFor(ctx, count, func(start, end int64) error {
		xRaw := make([]byte, width)
		wRaw := make([]byte, width)
		outRaw := make([]byte, width)
		xCoords := [4]int64{}
		wCoords := [4]int64{}
		outCoords := [4]int64{}
		for idx := start; idx < end; idx++ {
			if (idx-start)&255 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			rem := idx
			outCoords[3] = rem % outDims[3]
			rem /= outDims[3]
			outCoords[2] = rem % outDims[2]
			rem /= outDims[2]
			outCoords[1] = rem % outDims[1]
			rem /= outDims[1]
			outCoords[0] = rem
			n, oc, ho, wo := outCoords[0], outCoords[1], outCoords[2], outCoords[3]
			icBase := (oc / outPerGroup) * channelsPerGroup
			acc := float64(0)
			for icg := int64(0); icg < channelsPerGroup; icg++ {
				ic := icBase + icg
				for kh := int64(0); kh < wDims[2]; kh++ {
					hi := ho*params.stride[0] - params.padding[0] + kh*params.dilation[0]
					if hi < 0 || hi >= xDims[2] {
						continue
					}
					for kw := int64(0); kw < wDims[3]; kw++ {
						wi := wo*params.stride[1] - params.padding[1] + kw*params.dilation[1]
						if wi < 0 || wi >= xDims[3] {
							continue
						}
						xCoords[0], xCoords[1], xCoords[2], xCoords[3] = n, ic, hi, wi
						xv, err := readFloatAt(call.Inputs[0], xStrides, xCoords[:], spec.DType, xRaw)
						if err != nil {
							return err
						}
						wCoords[0], wCoords[1], wCoords[2], wCoords[3] = oc, icg, kh, kw
						wv, err := readFloatAt(call.Inputs[1], wStrides, wCoords[:], spec.DType, wRaw)
						if err != nil {
							return err
						}
						acc += xv * wv
					}
				}
			}
			encodeFloat(spec.DType, acc, outRaw)
			if err := writeFloatAt(out, outStrides, outCoords[:], outRaw); err != nil {
				return err
			}
		}
		return nil
	})
}
