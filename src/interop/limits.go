package interop

import (
	"errors"
	"fmt"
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

// IsResourceLimit melaporkan apakah err adalah ResourceLimitError.
func IsResourceLimit(err error) bool {
	var limitError *ResourceLimitError
	return err != nil && errors.As(err, &limitError)
}
