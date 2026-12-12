package tensor

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// Regresi A5: Cast int64<->uint64 lewat float64 kehilangan presisi
// di atas 2^53 padahal konversi integernya eksak/saturasi murni.
func TestCastInt64Uint64Exactness(t *testing.T) {
	// uint64 2^63-511 -> int64 harus persis nilai itu (bukan MaxInt64
	// hasil pembulatan float64 ke 2^63).
	srcU, err := From([]uint64{9223372036854775297}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer srcU.Close()
	outI, err := Cast(srcU, dtype.Int64)
	if err != nil {
		t.Fatal(err)
	}
	defer outI.Close()
	gotI, err := Read[int64](outI)
	if err != nil {
		t.Fatal(err)
	}
	if gotI[0] != 9223372036854775297 {
		t.Fatalf("uint64->int64 = %d, want exact 9223372036854775297", gotI[0])
	}

	// int64 MaxInt64 -> uint64 harus persis MaxInt64 (widening eksak).
	srcI, err := From([]int64{math.MaxInt64}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer srcI.Close()
	outU, err := Cast(srcI, dtype.Uint64)
	if err != nil {
		t.Fatal(err)
	}
	defer outU.Close()
	gotU, err := Read[uint64](outU)
	if err != nil {
		t.Fatal(err)
	}
	if gotU[0] != uint64(math.MaxInt64) {
		t.Fatalf("int64->uint64 = %d, want exact %d", gotU[0], uint64(math.MaxInt64))
	}

	// Saturasi tetap: uint64 max -> int64 = MaxInt64; int64 negatif -> uint64 = 0.
	srcMax, err := From([]uint64{math.MaxUint64}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer srcMax.Close()
	outMax, err := Cast(srcMax, dtype.Int64)
	if err != nil {
		t.Fatal(err)
	}
	defer outMax.Close()
	gotMax, _ := Read[int64](outMax)
	if gotMax[0] != math.MaxInt64 {
		t.Fatalf("MaxUint64->int64 = %d, want saturated MaxInt64", gotMax[0])
	}
	srcNeg, err := From([]int64{-5}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer srcNeg.Close()
	outNeg, err := Cast(srcNeg, dtype.Uint8)
	if err != nil {
		t.Fatal(err)
	}
	defer outNeg.Close()
	gotNeg, _ := Read[uint8](outNeg)
	if gotNeg[0] != 0 {
		t.Fatalf("-5 -> uint8 = %d, want saturated 0", gotNeg[0])
	}
}
