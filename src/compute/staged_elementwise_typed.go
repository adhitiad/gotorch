package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// executeElementwiseSameShapeTyped adalah jalur cepat elementwise contiguous
// (T44.2) untuk kasus seluruh input berruang sama dengan output: indeks
// linearnya identitas, sehingga perulangan tidak memerlukan
// linearToCoords/broadcastContiguousIndex per elemen, dan nilai dibaca/
// ditulis melalui view bertipe atas span storage pinjaman. Aritmetika
// per elemen memakai elementwiseFloat yang sama dengan jalur generik dan
// konversi float32<->float64 yang eksak, sehingga hasil bit-sama dengan
// jalur decode per elemen. handled=false berarti pemanggil wajib memakai
// loop umum di executeElementwiseContiguous (dtype lain, broadcast, view
// tidak tersedia).
//
// Prasyarat keamanan yang sudah diputuskan pemanggil: directOut==true
// berarti span output tidak beralias dengan span input pinjaman mana pun
// (penjaga aliasesAnyInput + borrowedSpanOverlaps di pemanggil), sehingga
// penulisan langsung ke view output selama loop tidak menimpa input yang
// belum dibaca. View input hanya dibaca, dan tidak ada yang menahan view
// melebihi panggilan Execute sinkron ini.
// sameShapeContiguousInputs melaporkan apakah setiap input contiguous dan
// berruang sama dengan output (dims sudah dihitung pemanggil).
func sameShapeContiguousInputs(inputs []Argument, outDims []int64, inputDims [][]int64) bool {
	if len(inputs) < 1 || len(inputs) > 2 {
		return false
	}
	for i, in := range inputs {
		if in.Metadata.Layout() != tensor.LayoutContiguous || !equalDims(inputDims[i], outDims) {
			return false
		}
	}
	return true
}

// Prasyarat: pemanggil sudah memastikan count>=1024, directOut dengan
// penjaga aliasing, dan sameShapeContiguousInputs berlaku. handled=false
// hanya bila view bertipe tidak tersedia (tak sejajar/bukan DirectAccess).
func (b *ReferenceCPUBackend) executeElementwiseSameShapeTyped(ctx context.Context, spec KernelSpec, inputs []Argument, out Argument, count int64) (bool, error) {
	isBinary := len(inputs) == 2
	switch spec.DType {
	case dtype.Float32:
		outView, ok := float32DirectView(out, count)
		if !ok {
			return false, nil
		}
		xView, ok := float32DirectView(inputs[0], count)
		if !ok {
			return false, nil
		}
		var zView []float32
		if isBinary {
			zView, ok = float32DirectView(inputs[1], count)
			if !ok {
				return false, nil
			}
		}
		// Native float32 loop untuk add/sub/mul (T48.1): komputasi langsung
		// dalam float32 tanpa promosi ke float64. Analisis double-rounding
		// (docs/internal/audit/TASK_48_REFERENCE_T48.1.md) membuktikan
		// hasil bit-identical dengan jalur float64-promosi untuk add/sub/mul.
		// Div dan semua op unary tetap di jalur float64-promosi sebagai
		// fallback.
		if isBinary &&
			(spec.Operation == OpAdd || spec.Operation == OpSub || spec.Operation == OpMul) {
			err := b.parallelFor(ctx, count, func(start, end int64) error {
				for i := start; i < end; i++ {
					if (i-start)&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					var z float32
					if isBinary {
						z = zView[i]
					}
					outView[i] = elementwiseFloat32(spec.Operation, xView[i], z, isBinary)
				}
				return nil
			})
			return true, err
		}
		err := b.parallelFor(ctx, count, func(start, end int64) error {
			for i := start; i < end; i++ {
				if (i-start)&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				x := float64(xView[i])
				var z float64
				if isBinary {
					z = float64(zView[i])
				}
				outView[i] = float32(elementwiseFloat(spec.Operation, x, z, isBinary))
			}
			return nil
		})
		return true, err
	case dtype.Float64:
		outView, ok := float64DirectView(out, count)
		if !ok {
			return false, nil
		}
		xView, ok := float64DirectView(inputs[0], count)
		if !ok {
			return false, nil
		}
		var zView []float64
		if isBinary {
			zView, ok = float64DirectView(inputs[1], count)
			if !ok {
				return false, nil
			}
		}
		err := b.parallelFor(ctx, count, func(start, end int64) error {
			for i := start; i < end; i++ {
				if (i-start)&1023 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				x := xView[i]
				var z float64
				if isBinary {
					z = zView[i]
				}
				outView[i] = elementwiseFloat(spec.Operation, x, z, isBinary)
			}
			return nil
		})
		return true, err
	default:
		return false, nil
	}
}
