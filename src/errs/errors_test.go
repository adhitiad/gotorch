// Package errs test verifies sentinel errors are comparable with errors.Is
// and support wrapped errors via errors.As.
package errs

import (
	"errors"
	"testing"
)

func TestSentinelErrorsComparable(t *testing.T) {
	cases := []struct {
		name string
		err  error
		is   error
	}{
		{"ErrInvalidArgument", ErrInvalidArgument, ErrInvalidArgument},
		{"ErrInvalidShape", ErrInvalidShape, ErrInvalidShape},
		{"ErrShapeOverflow", ErrShapeOverflow, ErrShapeOverflow},
		{"ErrUnsupportedDType", ErrUnsupportedDType, ErrUnsupportedDType},
		{"ErrInvalidLayout", ErrInvalidLayout, ErrInvalidLayout},
		{"ErrOutOfBounds", ErrOutOfBounds, ErrOutOfBounds},
		{"ErrStorageReleased", ErrStorageReleased, ErrStorageReleased},
		{"ErrInvalidState", ErrInvalidState, ErrInvalidState},
		{"ErrInvalidDistributedID", ErrInvalidDistributedID, ErrInvalidDistributedID},
		{"ErrUnsupportedOperation", ErrUnsupportedOperation, ErrUnsupportedOperation},
		{"ErrUnsupportedBackend", ErrUnsupportedBackend, ErrUnsupportedBackend},
		{"ErrOverlappingWrite", ErrOverlappingWrite, ErrOverlappingWrite},
		{"ErrInvalidSerialization", ErrInvalidSerialization, ErrInvalidSerialization},
		{"ErrUnsupportedSerializationVersion", ErrUnsupportedSerializationVersion, ErrUnsupportedSerializationVersion},
		{"ErrNoGradient", ErrNoGradient, ErrNoGradient},
		{"ErrGradientShapeMismatch", ErrGradientShapeMismatch, ErrGradientShapeMismatch},
		{"ErrOperationAlreadyRegistered", ErrOperationAlreadyRegistered, ErrOperationAlreadyRegistered},
		{"ErrGraphCycle", ErrGraphCycle, ErrGraphCycle},
		{"ErrNodeNotFound", ErrNodeNotFound, ErrNodeNotFound},
		{"ErrValueNotFound", ErrValueNotFound, ErrValueNotFound},
		{"ErrDuplicateNodeID", ErrDuplicateNodeID, ErrDuplicateNodeID},
		{"ErrDuplicateValueID", ErrDuplicateValueID, ErrDuplicateValueID},
		{"ErrInvalidGraph", ErrInvalidGraph, ErrInvalidGraph},
		{"ErrUnsupportedPlatform", ErrUnsupportedPlatform, ErrUnsupportedPlatform},
		{"ErrCPUFeaturesUnavailable", ErrCPUFeaturesUnavailable, ErrCPUFeaturesUnavailable},
		{"ErrResourceExhausted", ErrResourceExhausted, ErrResourceExhausted},
		{"ErrInternal", ErrInternal, ErrInternal},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if !errors.Is(tc.err, tc.is) {
				t.Fatalf("errors.Is(%v, %v) = false, want true", tc.err, tc.is)
			}
		})
	}
}

func TestSentinelErrorsDistinct(t *testing.T) {
	// Setiap sentinel harus berbeda satu sama lain.
	all := []error{
		ErrInvalidArgument, ErrInvalidShape, ErrShapeOverflow, ErrUnsupportedDType,
		ErrInvalidLayout, ErrOutOfBounds, ErrStorageReleased, ErrInvalidState,
		ErrInvalidDistributedID, ErrUnsupportedOperation, ErrUnsupportedBackend,
		ErrOverlappingWrite, ErrInvalidSerialization, ErrUnsupportedSerializationVersion,
		ErrNoGradient, ErrNonFiniteGradient, ErrEarlyStopping, ErrGradientShapeMismatch, ErrOperationAlreadyRegistered,
		ErrGraphCycle, ErrNodeNotFound, ErrValueNotFound, ErrDuplicateNodeID,
		ErrDuplicateValueID, ErrInvalidGraph, ErrUnsupportedPlatform,
		ErrCPUFeaturesUnavailable, ErrResourceExhausted, ErrInternal,
	}
	for i := 0; i < len(all); i++ {
		for j := i + 1; j < len(all); j++ {
			if errors.Is(all[i], all[j]) {
				t.Fatalf("sentinel %v and %v should be distinct but errors.Is returns true", all[i], all[j])
			}
		}
	}
}

type wrappedError struct {
	error
	code string
}

func (w *wrappedError) Unwrap() error { return w.error }

func TestWrappedSentinelSupportsErrorsAs(t *testing.T) {
	wrapped := &wrappedError{error: ErrResourceExhausted, code: "RES_EXH"}
	var target *wrappedError
	if !errors.As(wrapped, &target) {
		t.Fatal("errors.As should find wrapped error")
	}
	if target.code != "RES_EXH" {
		t.Fatalf("errors.As returned code %q, want %q", target.code, "RES_EXH")
	}
	if !errors.Is(wrapped, ErrResourceExhausted) {
		t.Fatal("errors.Is should find ErrResourceExhausted through wrapper")
	}
}

func TestErrorMessagesNonEmpty(t *testing.T) {
	cases := []error{
		ErrInvalidArgument, ErrInvalidShape, ErrShapeOverflow, ErrUnsupportedDType,
		ErrInvalidLayout, ErrOutOfBounds, ErrStorageReleased, ErrInvalidState,
		ErrInvalidDistributedID, ErrUnsupportedOperation, ErrUnsupportedBackend,
		ErrOverlappingWrite, ErrInvalidSerialization, ErrUnsupportedSerializationVersion,
		ErrNoGradient, ErrNonFiniteGradient, ErrEarlyStopping, ErrGradientShapeMismatch, ErrOperationAlreadyRegistered,
		ErrGraphCycle, ErrNodeNotFound, ErrValueNotFound, ErrDuplicateNodeID,
		ErrDuplicateValueID, ErrInvalidGraph, ErrUnsupportedPlatform,
		ErrCPUFeaturesUnavailable, ErrResourceExhausted, ErrInternal,
	}
	for _, tc := range cases {
		if tc.Error() == "" {
			t.Fatalf("%v has empty error message", tc)
		}
	}
}
