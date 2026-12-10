package interop

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// TestSafetensorsHugeHeaderActualSaturates membuktikan ResourceLimitError
// untuk headerLength wire uint64 maksimal tidak wrap negatif pada field
// Actual (konversi int64(uint64) langsung menghasilkan -1).
func TestSafetensorsHugeHeaderActualSaturates(t *testing.T) {
	data := make([]byte, 8)
	binary.LittleEndian.PutUint64(data, math.MaxUint64)
	limits := DefaultSafetensorsLimits()
	_, err := ParseSafetensors(data, limits)
	var limitErr *ResourceLimitError
	if !errors.As(err, &limitErr) {
		t.Fatalf("err=%v, want ResourceLimitError", err)
	}
	if limitErr.Actual != math.MaxInt64 {
		t.Fatalf("Actual=%d, want saturasi MaxInt64", limitErr.Actual)
	}
	if limitErr.Allowed != int64(limits.MaxHeaderBytes) {
		t.Fatalf("Allowed=%d, want %d", limitErr.Allowed, limits.MaxHeaderBytes)
	}
}
