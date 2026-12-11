package training

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

// SFTBatch adalah satu batch SFT datar untuk jalur training berlabel
// (hasil collate data T34.1). InputIDs, Labels, dan AttentionMask
// memiliki panjang BatchSize*SeqLen dalam urutan row-major
// [batch][sequence]. Labels sejajar posisi dengan InputIDs:
// data.LabelIgnoreIndex untuk posisi prompt dan padding, ID token untuk
// posisi completion yang dilatih (pergeseran kausal dilakukan loss).
// AttentionMask bernilai 1 untuk token nyata dan 0 untuk padding;
// padding hanya di kanan per baris (pola 1...10...0) karena padding
// kiri/berlubang tidak bermakna untuk pelatihan kausal.
type SFTBatch struct {
	InputIDs      []int64
	Labels        []int64
	AttentionMask []int64
	BatchSize     int
	SeqLen        int
}

// NewSFTBatch membentuk SFTBatch dari baris-baris per sampel dan
// memvalidasinya. Semua baris harus memiliki panjang yang sama; input
// disalin sehingga perubahan slice pemanggil tidak memengaruhi batch.
// attention boleh nil, berarti semua posisi adalah token nyata.
func NewSFTBatch(inputIDs, labels, attention [][]int64) (SFTBatch, error) {
	if len(inputIDs) == 0 {
		return SFTBatch{}, fmt.Errorf("%w: batch has no rows", errs.ErrInvalidArgument)
	}
	if len(labels) != len(inputIDs) {
		return SFTBatch{}, fmt.Errorf("%w: %d input rows but %d label rows", errs.ErrInvalidArgument, len(inputIDs), len(labels))
	}
	if attention != nil && len(attention) != len(inputIDs) {
		return SFTBatch{}, fmt.Errorf("%w: %d input rows but %d attention rows", errs.ErrInvalidArgument, len(inputIDs), len(attention))
	}
	seqLen := len(inputIDs[0])
	if seqLen == 0 {
		return SFTBatch{}, fmt.Errorf("%w: sequence length must be positive", errs.ErrInvalidArgument)
	}
	flatten := func(rows [][]int64, name string) ([]int64, error) {
		out := make([]int64, 0, len(rows)*seqLen)
		for i, row := range rows {
			if len(row) != seqLen {
				return nil, fmt.Errorf("%w: %s row %d length %d, want %d (rectangular batch)", errs.ErrInvalidArgument, name, i, len(row), seqLen)
			}
			out = append(out, row...)
		}
		return out, nil
	}
	flatIDs, err := flatten(inputIDs, "input_ids")
	if err != nil {
		return SFTBatch{}, err
	}
	flatLabels, err := flatten(labels, "labels")
	if err != nil {
		return SFTBatch{}, err
	}
	var flatAttention []int64
	if attention == nil {
		flatAttention = make([]int64, len(flatIDs))
		for i := range flatAttention {
			flatAttention[i] = 1
		}
	} else {
		flatAttention, err = flatten(attention, "attention_mask")
		if err != nil {
			return SFTBatch{}, err
		}
	}
	batch := SFTBatch{
		InputIDs:      flatIDs,
		Labels:        flatLabels,
		AttentionMask: flatAttention,
		BatchSize:     len(inputIDs),
		SeqLen:        seqLen,
	}
	if err := batch.Validate(); err != nil {
		return SFTBatch{}, err
	}
	return batch, nil
}

// Validate memeriksa konsistensi bentuk dan semantik batch datar:
// panjang cocok dengan BatchSize*SeqLen tanpa overflow, input ID
// non-negatif, label hanya LabelIgnoreIndex atau ID non-negatif,
// attention hanya 0/1, posisi padding wajib berlabel ignore, dan setiap
// baris memiliki minimal satu token nyata serta satu target latih pada
// posisi >= 1 (posisi 0 tidak memiliki prediktor kausal).
func (b SFTBatch) Validate() error {
	if b.BatchSize <= 0 || b.SeqLen <= 0 {
		return fmt.Errorf("%w: batch size and sequence length must be positive", errs.ErrInvalidArgument)
	}
	if int64(b.BatchSize) > int64(math.MaxInt64)/int64(b.SeqLen) {
		return fmt.Errorf("%w: batch shape overflows", errs.ErrShapeOverflow)
	}
	want := b.BatchSize * b.SeqLen
	if len(b.InputIDs) != want || len(b.Labels) != want || len(b.AttentionMask) != want {
		return fmt.Errorf("%w: flat lengths ids=%d labels=%d attention=%d, want %d", errs.ErrInvalidArgument, len(b.InputIDs), len(b.Labels), len(b.AttentionMask), want)
	}
	for row := 0; row < b.BatchSize; row++ {
		real := 0
		targets := 0
		seenPadding := false
		for pos := 0; pos < b.SeqLen; pos++ {
			i := row*b.SeqLen + pos
			if b.InputIDs[i] < 0 {
				return fmt.Errorf("%w: input id at [%d][%d] is %d", errs.ErrInvalidArgument, row, pos, b.InputIDs[i])
			}
			if b.Labels[i] < data.LabelIgnoreIndex || (b.Labels[i] < 0 && b.Labels[i] != data.LabelIgnoreIndex) {
				return fmt.Errorf("%w: label at [%d][%d] is %d, want ignore index %d or a non-negative token id", errs.ErrInvalidArgument, row, pos, b.Labels[i], data.LabelIgnoreIndex)
			}
			switch b.AttentionMask[i] {
			case 0:
				seenPadding = true
				if b.Labels[i] != data.LabelIgnoreIndex {
					return fmt.Errorf("%w: padding at [%d][%d] carries label %d, want ignore index", errs.ErrInvalidArgument, row, pos, b.Labels[i])
				}
			case 1:
				if seenPadding {
					return fmt.Errorf("%w: attention row %d is not right-padded (real token after padding at [%d][%d])", errs.ErrInvalidArgument, row, row, pos)
				}
				real++
				if b.Labels[i] != data.LabelIgnoreIndex {
					if pos == 0 {
						return fmt.Errorf("%w: target at [%d][0] has no causal predictor", errs.ErrInvalidArgument, row)
					}
					targets++
				}
			default:
				return fmt.Errorf("%w: attention value at [%d][%d] is %d, want 0/1", errs.ErrInvalidArgument, row, pos, b.AttentionMask[i])
			}
		}
		if real == 0 {
			return fmt.Errorf("%w: batch row %d has no real tokens", errs.ErrInvalidArgument, row)
		}
		if targets == 0 {
			return fmt.Errorf("%w: batch row %d has no trainable target token", errs.ErrInvalidArgument, row)
		}
	}
	return nil
}

// isRightPaddedAttention melaporkan apakah satu baris attention
// mengikuti pola padding kanan (semua 1 lalu semua 0).
func isRightPaddedAttention(attention []int64) bool {
	seenPadding := false
	for _, a := range attention {
		if a == 0 {
			seenPadding = true
		} else if seenPadding {
			return false
		}
	}
	return true
}
