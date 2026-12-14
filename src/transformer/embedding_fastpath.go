package transformer

import (
	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Jalur cepat inferensi TokenEmbedding (TASK_48 T48.4).
//
// Profil CPU satu langkah KV decode SmolLM2 menunjukkan
// TokenEmbedding menghabiskan sekitar 9,7 detik kumulatif dari
// 165 detik sesi profil: jalur lama menyalin seluruh tabel embedding
// [vocab, dim] lewat leaf parameter per langkah, lalu nn.Embedding
// mengonversinya ke []float64, padahal yang dibutuhkan hanya baris
// untuk token pada langkah itu (decode: satu baris). Jalur cepat ini
// mengumpulkan tepat baris-baris tersebut dari storage pinjaman
// parameter tanpa menyalin tabel:
//
//   - hanya aktif pada context borrowed-leaves, kontrak inferensi
//     yang sama dengan jalur cepat Linear (leaf output tanpa node
//     backward; Backward hanya tersedia pada context biasa);
//   - syarat lain: tabel contiguous float32/float64 berbentuk
//     [vocab, Dim], token int64 rank-2, dan semua indeks dalam
//     rentang; syarat mana pun yang gagal mengembalikan
//     handled=false agar pemanggil memakai jalur lama termasuk
//     error kanonisnya (bentuk token salah, indeks di luar rentang).
//
// Hasil gather identik dengan jalur lama: baris disalin apa adanya
// dalam dtype tabel, tanpa konversi float64 perantara, sehingga
// output bit-identical terhadap nn.Embedding pada dtype yang sama.
func (e *TokenEmbedding) embeddingFastPath(ctx *nn.Context, tokens *autograd.Variable) (*autograd.Variable, bool, error) {
	if !ctx.BorrowedLeaves() {
		return nil, false, nil
	}
	weight := e.Weight.Value()
	if weight == nil {
		return nil, false, nil
	}
	weightMeta, err := weight.Metadata()
	if err != nil {
		return nil, false, nil
	}
	weightDims := weightMeta.Shape().Dims()
	if len(weightDims) != 2 || weightDims[1] != e.Dim || weightDims[0] <= 0 {
		return nil, false, nil
	}
	weightDType := weightMeta.DType()
	if (weightDType != dtype.Float32 && weightDType != dtype.Float64) ||
		weightMeta.Layout() != tensor.LayoutContiguous {
		return nil, false, nil
	}
	tokenValue, err := tokens.Value()
	if err != nil {
		return nil, false, nil
	}
	defer tokenValue.Close()
	tokenDims, tokenType, err := tensorDims(tokenValue)
	if err != nil || len(tokenDims) != 2 || tokenType != dtype.Int64 {
		return nil, false, nil
	}
	batch, length := tokenDims[0], tokenDims[1]
	if batch <= 0 || length <= 0 {
		return nil, false, nil
	}
	indices, err := tensor.Read[int64](tokenValue)
	if err != nil {
		return nil, false, nil
	}
	vocab := weightDims[0]
	for _, index := range indices {
		if index < 0 || index >= vocab {
			return nil, false, nil
		}
	}

	// Gerbang lolos sejak titik ini.
	var outTensor *tensor.Tensor
	switch weightDType {
	case dtype.Float32:
		gathered := make([]float32, 0, len(indices)*int(e.Dim))
		for _, index := range indices {
			row, err := weight.Narrow(0, index, 1)
			if err != nil {
				return nil, true, err
			}
			values, err := tensor.Read[float32](row)
			_ = row.Close()
			if err != nil {
				return nil, true, err
			}
			gathered = append(gathered, values...)
		}
		outTensor, err = tensor.NewTensor(dtype.Float32, batch, length, e.Dim)
		if err != nil {
			return nil, true, err
		}
		if err := tensor.Write(outTensor, gathered); err != nil {
			_ = outTensor.Close()
			return nil, true, err
		}
	case dtype.Float64:
		gathered := make([]float64, 0, len(indices)*int(e.Dim))
		for _, index := range indices {
			row, err := weight.Narrow(0, index, 1)
			if err != nil {
				return nil, true, err
			}
			values, err := tensor.Read[float64](row)
			_ = row.Close()
			if err != nil {
				return nil, true, err
			}
			gathered = append(gathered, values...)
		}
		outTensor, err = tensor.NewTensor(dtype.Float64, batch, length, e.Dim)
		if err != nil {
			return nil, true, err
		}
		if err := tensor.Write(outTensor, gathered); err != nil {
			_ = outTensor.Close()
			return nil, true, err
		}
	default:
		return nil, false, nil
	}
	variable, err := variableFromTensor(ctx, outTensor, false)
	if err != nil {
		return nil, true, err
	}
	return variable, true, nil
}
