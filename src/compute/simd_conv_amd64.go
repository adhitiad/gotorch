//go:build goexperiment.simd && amd64

package compute

import (
	"context"

	"simd/archsimd"
)

// simdConv2DFloat32 menjalankan subset conv2d terdeklarasi: NCHW kontigu,
// float32, stride (1,1), dilation (1,1), padding dan groups bebas, tanpa alias.
// Akumulasi per elemen mengikuti urutan (icg, kh, kw) menaik seperti reference.
// Akumulator vektor dipegang di register selama loop kw (register blocking)
// dan hanya di-load/store sekali per blok per (icg, kh).
func simdConv2DFloat32(ctx context.Context, x, w, out []float32, xDims, wDims, outDims []int64, pad [2]int64, groups int64, workers int) error {
	const lanes = 8
	channelsPerGroup := wDims[1]
	outPerGroup := outDims[1] / groups
	rows := outDims[0] * outDims[1] * outDims[2]
	nkw := wDims[3]
	interiorLo, interiorHi := clampRange(pad[1], xDims[3]+pad[1]-(nkw-1), outDims[3])
	backend := &simdCPUBackend{workers: workers}
	return backend.parallelFor(ctx, rows, func(start, end int64) error {
		acc := make([]float32, outDims[3])
		for row := start; row < end; row++ {
			if (row-start)&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			n, oc, ho := convRowCoords(row, outDims)
			icBase := (oc / outPerGroup) * channelsPerGroup
			for i := range acc {
				acc[i] = 0
			}
			for icg := int64(0); icg < channelsPerGroup; icg++ {
				ic := icBase + icg
				for kh := int64(0); kh < wDims[2]; kh++ {
					hi := ho - pad[0] + kh
					if hi < 0 || hi >= xDims[2] {
						continue
					}
					xRow := ((n*xDims[1]+ic)*xDims[2] + hi) * xDims[3]
					wRow := ((oc*wDims[1]+icg)*wDims[2] + kh) * wDims[3]
					// Interior: semua tap kw dalam batas.
					wo := interiorLo
					for ; wo+lanes <= interiorHi; wo += lanes {
						av := archsimd.LoadFloat32x8(acc[wo:])
						for kw := int64(0); kw < nkw; kw++ {
							wv := archsimd.BroadcastFloat32x8(w[wRow+kw])
							xv := archsimd.LoadFloat32x8(x[xRow+wo-pad[1]+kw:])
							av = av.Add(xv.Mul(wv))
						}
						av.Store(acc[wo:])
					}
					for ; wo < interiorHi; wo++ {
						for kw := int64(0); kw < nkw; kw++ {
							acc[wo] += x[xRow+wo-pad[1]+kw] * w[wRow+kw]
						}
					}
					// Tepi kiri/kanan: tiap tap dengan batas eksplisit.
					for edge := int64(0); edge < interiorLo; edge++ {
						for kw := int64(0); kw < nkw; kw++ {
							if wi := edge - pad[1] + kw; wi >= 0 && wi < xDims[3] {
								acc[edge] += x[xRow+wi] * w[wRow+kw]
							}
						}
					}
					for edge := interiorHi; edge < outDims[3]; edge++ {
						for kw := int64(0); kw < nkw; kw++ {
							if wi := edge - pad[1] + kw; wi >= 0 && wi < xDims[3] {
								acc[edge] += x[xRow+wi] * w[wRow+kw]
							}
						}
					}
				}
			}
			copy(out[row*outDims[3]:(row+1)*outDims[3]], acc)
		}
		return nil
	})
}

// simdConv2DFloat64 adalah pasangan float64 dari simdConv2DFloat32.
func simdConv2DFloat64(ctx context.Context, x, w, out []float64, xDims, wDims, outDims []int64, pad [2]int64, groups int64, workers int) error {
	const lanes = 4
	channelsPerGroup := wDims[1]
	outPerGroup := outDims[1] / groups
	rows := outDims[0] * outDims[1] * outDims[2]
	nkw := wDims[3]
	interiorLo, interiorHi := clampRange(pad[1], xDims[3]+pad[1]-(nkw-1), outDims[3])
	backend := &simdCPUBackend{workers: workers}
	return backend.parallelFor(ctx, rows, func(start, end int64) error {
		acc := make([]float64, outDims[3])
		for row := start; row < end; row++ {
			if (row-start)&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			n, oc, ho := convRowCoords(row, outDims)
			icBase := (oc / outPerGroup) * channelsPerGroup
			for i := range acc {
				acc[i] = 0
			}
			for icg := int64(0); icg < channelsPerGroup; icg++ {
				ic := icBase + icg
				for kh := int64(0); kh < wDims[2]; kh++ {
					hi := ho - pad[0] + kh
					if hi < 0 || hi >= xDims[2] {
						continue
					}
					xRow := ((n*xDims[1]+ic)*xDims[2] + hi) * xDims[3]
					wRow := ((oc*wDims[1]+icg)*wDims[2] + kh) * wDims[3]
					wo := interiorLo
					for ; wo+lanes <= interiorHi; wo += lanes {
						av := archsimd.LoadFloat64x4(acc[wo:])
						for kw := int64(0); kw < nkw; kw++ {
							wv := archsimd.BroadcastFloat64x4(w[wRow+kw])
							xv := archsimd.LoadFloat64x4(x[xRow+wo-pad[1]+kw:])
							av = av.Add(xv.Mul(wv))
						}
						av.Store(acc[wo:])
					}
					for ; wo < interiorHi; wo++ {
						for kw := int64(0); kw < nkw; kw++ {
							acc[wo] += x[xRow+wo-pad[1]+kw] * w[wRow+kw]
						}
					}
					for edge := int64(0); edge < interiorLo; edge++ {
						for kw := int64(0); kw < nkw; kw++ {
							if wi := edge - pad[1] + kw; wi >= 0 && wi < xDims[3] {
								acc[edge] += x[xRow+wi] * w[wRow+kw]
							}
						}
					}
					for edge := interiorHi; edge < outDims[3]; edge++ {
						for kw := int64(0); kw < nkw; kw++ {
							if wi := edge - pad[1] + kw; wi >= 0 && wi < xDims[3] {
								acc[edge] += x[xRow+wi] * w[wRow+kw]
							}
						}
					}
				}
			}
			copy(out[row*outDims[3]:(row+1)*outDims[3]], acc)
		}
		return nil
	})
}
