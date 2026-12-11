package data

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestDPOCollateRejectsOverlongSequences mempin bug-hunt C8:
// urutan yang melebihi maxLen ditolak untuk kedua kebijakan
// truncation, karena loss mask tidak dapat disejajarkan dengan
// aman setelah pemotongan (mask khusus diambil dari encoding
// penuh sementara ID yang dipotong).
func TestDPOCollateRejectsOverlongSequences(t *testing.T) {
	tok := newMockTokenizer()
	samples := []Sample{
		mustSample(t, map[string]any{
			"prompt":   "abcdabcd",
			"chosen":   "efgh",
			"rejected": "ijkl",
		}),
	}
	for _, policy := range []TruncationPolicy{TruncateEnd, TruncateStart, TruncateNone} {
		collate, err := NewDPOCollate(tok, 8, policy)
		if err != nil {
			t.Fatal(err)
		}
		batch, err := collate.Collate(context.Background(), samples, []int64{0})
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("policy %s: err=%v batch=%v, want ErrInvalidArgument tanpa batch", policy, err, batch)
		}
		if batch != nil {
			t.Fatalf("policy %s: batch harus nil saat overlong ditolak", policy)
		}
	}
	// Dalam batas tetap diterima untuk semua kebijakan.
	short := []Sample{
		mustSample(t, map[string]any{"prompt": "ab", "chosen": "cd", "rejected": "ef"}),
	}
	for _, policy := range []TruncationPolicy{TruncateEnd, TruncateStart, TruncateNone} {
		collate, err := NewDPOCollate(tok, 32, policy)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := collate.Collate(context.Background(), short, []int64{0}); err != nil {
			t.Fatalf("policy %s urutan pendek: %v", policy, err)
		}
	}
}
