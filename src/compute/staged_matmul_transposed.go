package compute

import (
	"context"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Kernel matmul typed untuk operand B tertranspos (TASK_48 T48.4).
//
// Bobot Linear nn disimpan sebagai [out, in] contiguous, sehingga
// pemakaian langsung sebagai operand kanan matmul membutuhkan view
// tertranspos [in, out] dengan strides [1, in]. Jalur lama memaksa
// staging []float64 penuh atas salinan tertranspos bobot pada setiap
// panggilan (profil T48.4: transpose2D + readValues mendominasi satu
// langkah decode SmolLM2). Kernel ini membaca view bertipe langsung
// atas storage pinjaman: B dibaca sebagai baris-baris [out, in] yang
// berurutan, A dan output dibaca/ditulis sebagai view contiguous.
//
// Aritmetika identik dengan jalur staging lama: konversi float32 ->
// float64 per elemen (eksak), produk float64, dan penjumlahan
// sekuensial menaik atas indeks k per elemen output, lalu pembulatan
// akhir ke dtype output. Urutan akumulasi tidak bergantung pada
// paralelisme baris, sehingga hasil bit-sama dengan jalur generik.
//
// handled=false berarti syarat kernel tidak terpenuhi (dtype lain,
// pola stride bukan transpos-contiguous, view tidak tersedia, atau
// output beralias dengan input) dan pemanggil wajib memakai jalur
// lama; kegagalan di sini tidak pernah menelan error eksekusi.
//
// Bentuk tiga input (bias rank-1 [n] sebagai input ketiga, hanya
// untuk OpMatMul) menambahkan epilog bias dalam float64 sebelum
// pembulatan akhir — bit-identical dengan jalur Linear lama yang
// menambahkannya sebelum konversi ke dtype output. Fallback untuk
// bentuk tiga input selalu sadar-bias (kernel typed contiguous atau
// generik); tidak ada jalur yang membuang bias secara senyap.

// transposedBDims memvalidasi pola matmul A[m,k] @ B[k,n] dengan B
// berupa transpos dari storage contiguous [n,k] (strides [1,k]).
// Mengembalikan m, k, n dan ok=false bila pola tidak persis cocok.
func transposedBDims(aArg, bArg, outArg Argument) (m, k, n int64, ok bool) {
	aDims := aArg.Metadata.Shape().Dims()
	bDims := bArg.Metadata.Shape().Dims()
	outDims := outArg.Metadata.Shape().Dims()
	if len(aDims) != 2 || len(bDims) != 2 || len(outDims) != 2 {
		return 0, 0, 0, false
	}
	m, k = aDims[0], aDims[1]
	n = bDims[1]
	if bDims[0] != k || outDims[0] != m || outDims[1] != n {
		return 0, 0, 0, false
	}
	// k==0 dan n==0 ditangani jalur generik lama (output nol tanpa
	// pembacaan operand); m==0 tidak punya pekerjaan.
	if m <= 0 || k <= 0 || n <= 0 {
		return 0, 0, 0, false
	}
	if aArg.Metadata.Layout() != tensor.LayoutContiguous ||
		outArg.Metadata.Layout() != tensor.LayoutContiguous {
		return 0, 0, 0, false
	}
	strides := bArg.Metadata.Strides()
	if len(strides) != 2 || strides[0] != 1 || strides[1] != k {
		return 0, 0, 0, false
	}
	return m, k, n, true
}

// executeMatMulTransposedBTyped menjalankan matmul dengan B
// tertranspos-contiguous atas view bertipe langsung. Lihat komentar
// paket di atas berkas ini untuk kontrak aritmetika dan fallback.
func (b *ReferenceCPUBackend) executeMatMulTransposedBTyped(ctx context.Context, spec KernelSpec, call Invocation, out Argument, applyRelu bool) (bool, error) {
	m, k, n, ok := transposedBDims(call.Inputs[0], call.Inputs[1], out)
	if !ok {
		return false, nil
	}
	// Output ditulis langsung per baris setelah baris itu selesai
	// dihitung; bila storage output beralias dengan operand mana pun,
	// penulisan itu dapat menimpa operand yang belum dibaca.
	if storagesOverlap(out.Storage, call.Inputs[0].Storage) ||
		storagesOverlap(out.Storage, call.Inputs[1].Storage) {
		return false, nil
	}
	hasBias := len(call.Inputs) == 3
	if hasBias && applyRelu {
		return false, nil
	}
	if hasBias && storagesOverlap(out.Storage, call.Inputs[2].Storage) {
		return false, nil
	}
	switch spec.DType {
	case dtype.Float32:
		aView, aOK := float32DirectView(call.Inputs[0], m*k)
		if !aOK {
			return false, nil
		}
		// View B dibaca sebagai storage di baliknya: contiguous
		// [n, k], yaitu baris j adalah kolom j dari B logis.
		bView, bOK := float32DirectView(call.Inputs[1], k*n)
		if !bOK {
			return false, nil
		}
		outView, outOK := float32DirectView(out, m*n)
		if !outOK {
			return false, nil
		}
		var biasView []float32
		if hasBias {
			biasDims := call.Inputs[2].Metadata.Shape().Dims()
			if len(biasDims) != 1 || biasDims[0] != n ||
				call.Inputs[2].Metadata.DType() != dtype.Float32 {
				return false, nil
			}
			view, viewOK := float32DirectView(call.Inputs[2], n)
			if !viewOK {
				return false, nil
			}
			biasView = view
		}
		err := b.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			for r := rowStart; r < rowEnd; r++ {
				aRow := aView[r*k : (r+1)*k]
				outRow := outView[r*n : (r+1)*n]
				for j := int64(0); j < n; j++ {
					bRow := bView[j*k : (j+1)*k]
					acc := float64(0)
					// Loop range atas aRow menghilangkan satu
					// bounds-check per iterasi; urutan akumulasi
					// menaik atas k tidak berubah.
					for kk, av := range aRow {
						if kk&4095 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						acc += float64(av) * float64(bRow[kk])
					}
					if hasBias {
						acc += float64(biasView[j])
					}
					if applyRelu {
						acc = reluFloat64(acc)
					}
					outRow[j] = float32(acc)
				}
			}
			return nil
		})
		if err != nil {
			return true, err
		}
		return true, nil
	case dtype.Float64:
		aView, aOK := float64DirectView(call.Inputs[0], m*k)
		if !aOK {
			return false, nil
		}
		bView, bOK := float64DirectView(call.Inputs[1], k*n)
		if !bOK {
			return false, nil
		}
		outView, outOK := float64DirectView(out, m*n)
		if !outOK {
			return false, nil
		}
		var biasView []float64
		if hasBias {
			biasDims := call.Inputs[2].Metadata.Shape().Dims()
			if len(biasDims) != 1 || biasDims[0] != n ||
				call.Inputs[2].Metadata.DType() != dtype.Float64 {
				return false, nil
			}
			view, viewOK := float64DirectView(call.Inputs[2], n)
			if !viewOK {
				return false, nil
			}
			biasView = view
		}
		err := b.parallelFor(ctx, m, func(rowStart, rowEnd int64) error {
			for r := rowStart; r < rowEnd; r++ {
				aRow := aView[r*k : (r+1)*k]
				outRow := outView[r*n : (r+1)*n]
				for j := int64(0); j < n; j++ {
					bRow := bView[j*k : (j+1)*k]
					acc := float64(0)
					// Loop range atas aRow menghilangkan satu
					// bounds-check per iterasi; urutan akumulasi
					// menaik atas k tidak berubah.
					for kk, av := range aRow {
						if kk&4095 == 0 {
							if err := ctx.Err(); err != nil {
								return err
							}
						}
						acc += av * bRow[kk]
					}
					if hasBias {
						acc += biasView[j]
					}
					if applyRelu {
						acc = reluFloat64(acc)
					}
					outRow[j] = acc
				}
			}
			return nil
		})
		if err != nil {
			return true, err
		}
		return true, nil
	default:
		return false, nil
	}
}
