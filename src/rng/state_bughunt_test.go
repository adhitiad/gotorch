package rng

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestUnmarshalStateRejectsExcessiveDraws mempin bug-hunt D9.
func TestUnmarshalStateRejectsExcessiveDraws(t *testing.T) {
	buf := make([]byte, 16)
	binary.LittleEndian.PutUint64(buf[8:16], math.MaxUint64)
	if _, err := UnmarshalState(buf); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("draws MaxUint64: %v, want ErrInvalidArgument", err)
	}
	binary.LittleEndian.PutUint64(buf[8:16], MaxDrawCount+1)
	if _, err := UnmarshalState(buf); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("draws di atas batas: %v, want ErrInvalidArgument", err)
	}
	binary.LittleEndian.PutUint64(buf[8:16], MaxDrawCount)
	state, err := UnmarshalState(buf)
	if err != nil {
		t.Fatalf("draws pada batas harus diterima: %v", err)
	}
	if state.DrawCount != MaxDrawCount {
		t.Fatalf("DrawCount = %d, want %d", state.DrawCount, MaxDrawCount)
	}
}
