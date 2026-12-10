package compute

import (
	"math"
	"testing"
)

// Bug hunt B3 (compute): convOutSize dengan kernel raksasa dan
// dilation harus menolak (0 = tidak muat), bukan overflow ke bentuk
// positif palsu.
func TestBughuntConvOutSizeOverflow(t *testing.T) {
	if got := convOutSize(10, math.MaxInt64, 1, 0, 2); got != 0 {
		t.Fatalf("convOutSize overflow got %d, want 0", got)
	}
	if got := convOutSize(10, 3, 1, math.MaxInt64, 1); got != 0 {
		t.Fatalf("convOutSize padding overflow got %d, want 0", got)
	}
}
