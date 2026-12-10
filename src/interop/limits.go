package interop

import (
	"errors"
	"fmt"
	"math"
)

// ResourceLimitError menjelaskan batas sumber daya interop yang dilampaui.
type ResourceLimitError struct {
	Limit   string
	Actual  int64
	Allowed int64
}

func (e *ResourceLimitError) Error() string {
	return fmt.Sprintf("%s limit exceeded: actual %d, allowed %d", e.Limit, e.Actual, e.Allowed)
}

// saturatingInt64 mengonversi nilai wire uint64 menjadi int64 untuk
// field pelaporan ResourceLimitError.Actual. Nilai di atas math.MaxInt64
// dijenuhkan ke math.MaxInt64 agar Actual tidak pernah wrap negatif;
// perbandingan batas selalu dilakukan dalam uint64 sebelum konversi ini.
func saturatingInt64(value uint64) int64 {
	if value > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(value)
}

// IsResourceLimit melaporkan apakah err adalah ResourceLimitError.
func IsResourceLimit(err error) bool {
	var limitError *ResourceLimitError
	return err != nil && errors.As(err, &limitError)
}
