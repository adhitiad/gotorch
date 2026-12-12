package data

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// TruncateEncoding memotong Encoding ke paling banyak maxLen token sesuai
// kebijakan, menjaga seluruh slice sejajar (ids/tokens/offsets/mask).
func TruncateEncoding(enc *Encoding, maxLen int, policy TruncationPolicy) (*Encoding, error) {
	if enc == nil {
		return nil, fmt.Errorf("%w: nil encoding", errs.ErrInvalidArgument)
	}
	if maxLen < 0 {
		return nil, fmt.Errorf("%w: max length must be non-negative, got %d", errs.ErrInvalidArgument, maxLen)
	}
	if !policy.IsValid() {
		return nil, fmt.Errorf("%w: unknown truncation policy %q", errs.ErrInvalidArgument, policy)
	}
	n := enc.Len()
	if n <= maxLen {
		return enc.Clone(), nil
	}
	if policy == TruncateNone {
		return nil, fmt.Errorf("%w: sequence length %d exceeds max %d", errs.ErrInvalidArgument, n, maxLen)
	}
	start := 0
	if policy == TruncateStart {
		start = n - maxLen
	}
	return NewEncoding(
		append([]int64(nil), enc.ids[start:start+maxLen]...),
		append([]string(nil), enc.tokens[start:start+maxLen]...),
		append([][2]int64(nil), enc.offsets[start:start+maxLen]...),
		append([]bool(nil), enc.specialMask[start:start+maxLen]...),
	)
}

// PadEncoding memanjangkan Encoding dengan token padID sampai maxLen.
// Token pad berupa string kosong dengan offset [0,0) dan mask khusus
// false. Masker perhatian yang dikembalikan bernilai 1 untuk token asli
// dan 0 untuk pad. Panjang yang sudah melebihi maxLen adalah error
// (padding tidak pernah memangkas; gunakan TruncateEncoding untuk itu).
func PadEncoding(enc *Encoding, padID int64, maxLen int, rightPad bool) (*Encoding, []bool, error) {
	if enc == nil {
		return nil, nil, fmt.Errorf("%w: nil encoding", errs.ErrInvalidArgument)
	}
	if maxLen < 0 {
		return nil, nil, fmt.Errorf("%w: max length must be non-negative, got %d", errs.ErrInvalidArgument, maxLen)
	}
	if int64(maxLen) > storage.MaxAllocationBytes/64 {
		return nil, nil, fmt.Errorf("%w: pad target length %d exceeds allocation limit", errs.ErrResourceExhausted, maxLen)
	}
	n := enc.Len()
	if n > maxLen {
		return nil, nil, fmt.Errorf("%w: sequence length %d exceeds pad target %d (truncate first)", errs.ErrInvalidArgument, n, maxLen)
	}
	pads := maxLen - n
	ids := make([]int64, 0, maxLen)
	tokens := make([]string, 0, maxLen)
	offsets := make([][2]int64, 0, maxLen)
	specialMask := make([]bool, 0, maxLen)
	attention := make([]bool, maxLen)
	appendPad := func() {
		ids = append(ids, padID)
		tokens = append(tokens, "")
		offsets = append(offsets, [2]int64{0, 0})
		specialMask = append(specialMask, false)
	}
	if !rightPad {
		for i := 0; i < pads; i++ {
			appendPad()
		}
	}
	ids = append(ids, enc.ids...)
	tokens = append(tokens, enc.tokens...)
	offsets = append(offsets, enc.offsets...)
	specialMask = append(specialMask, enc.specialMask...)
	for i := 0; i < n; i++ {
		attention[(maxLen-n)*(boolToInt(!rightPad))+i] = true
	}
	if rightPad {
		for i := 0; i < pads; i++ {
			appendPad()
		}
	}
	padded, err := NewEncoding(ids, tokens, offsets, specialMask)
	if err != nil {
		return nil, nil, err
	}
	return padded, attention, nil
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
