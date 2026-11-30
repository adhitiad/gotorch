package accelerator_test

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestOperatorAndToleranceValidation(t *testing.T) {
	for _, operator := range []accelerator.Operator{"matmul", "conv2d", "softmax", "op-1"} {
		if !operator.Valid() {
			t.Errorf("Operator(%q).Valid() = false", operator)
		}
		if err := operator.Validate(); err != nil {
			t.Errorf("Operator(%q).Validate() = %v", operator, err)
		}
	}
	invalidOperators := []accelerator.Operator{
		"",
		"bad op",
		"bad/op",
		accelerator.Operator(strings.Repeat("x", 65)),
	}
	for _, operator := range invalidOperators {
		wantError(t, operator.Validate(), errs.ErrInvalidArgument)
	}

	valid := []accelerator.Tolerance{
		{},
		{Absolute: 1e-3},
		{Relative: 1e-5},
		{ULPs: 4},
	}
	for _, tolerance := range valid {
		if !tolerance.Valid() || tolerance.String() == "" {
			t.Errorf("invalid tolerance %+v", tolerance)
		}
		if err := tolerance.Validate(); err != nil {
			t.Errorf("Validate(%+v) = %v", tolerance, err)
		}
	}
	if !(accelerator.Tolerance{}).Exact() {
		t.Fatal("zero tolerance must be exact")
	}

	invalid := []accelerator.Tolerance{
		{Absolute: -1},
		{Relative: -1},
		{ULPs: 4097},
		{Absolute: 1e13},
		{Relative: 2},
		{Absolute: math.NaN()},
		{Relative: math.Inf(1)},
	}
	for _, tolerance := range invalid {
		wantError(t, tolerance.Validate(), errs.ErrInvalidArgument)
	}
}

func TestToleranceAccepts(t *testing.T) {
	cases := []struct {
		name      string
		tolerance accelerator.Tolerance
		actual    float64
		reference float64
		want      bool
	}{
		{"exact", accelerator.Tolerance{}, 1, 1, true},
		{"absolute pass", accelerator.Tolerance{Absolute: 1e-3}, 1.0005, 1, true},
		{"absolute fail", accelerator.Tolerance{Absolute: 1e-4}, 1.0005, 1, false},
		{"relative pass", accelerator.Tolerance{Relative: 1e-3}, 1000.5, 1000, true},
		{"relative fail", accelerator.Tolerance{Relative: 1e-4}, 1000.5, 1000, false},
		{"ulps pass", accelerator.Tolerance{ULPs: 1}, math.Nextafter(1, 2), 1, true},
		{"ulps fail", accelerator.Tolerance{}, math.Nextafter(1, 2), 1, false},
		{"nan both", accelerator.Tolerance{}, math.NaN(), math.NaN(), true},
		{"nan one", accelerator.Tolerance{}, math.NaN(), 1, false},
		{"inf same", accelerator.Tolerance{}, math.Inf(1), math.Inf(1), true},
		{"inf sign", accelerator.Tolerance{}, math.Inf(1), math.Inf(-1), false},
	}
	for _, test := range cases {
		t.Run(test.name, func(t *testing.T) {
			if got := test.tolerance.Accepts(test.actual, test.reference); got != test.want {
				t.Fatalf("Accepts(%v, %v) = %v, want %v", test.actual, test.reference, got, test.want)
			}
		})
	}
}

func TestCoverageEntryValidation(t *testing.T) {
	valid := []accelerator.CoverageEntry{
		{
			Operator:  "matmul",
			DType:     dtype.Float32,
			Status:    accelerator.CoverageParityVerified,
			Tolerance: accelerator.Tolerance{Relative: 1e-5, ULPs: 4},
		},
		{
			Operator: "equal",
			DType:    dtype.Int32,
			Status:   accelerator.CoverageReference,
		},
		{
			Operator: "matmul",
			DType:    dtype.Float16,
			Status:   accelerator.CoverageUnsupported,
		},
	}
	for _, entry := range valid {
		if err := entry.Validate(); err != nil {
			t.Errorf("Validate(%+v) = %v", entry, err)
		}
	}

	invalid := []accelerator.CoverageEntry{
		{Operator: "", DType: dtype.Float32, Status: accelerator.CoverageReference},
		{Operator: "matmul", DType: dtype.Float32, Status: accelerator.CoverageInvalid},
		{Operator: "matmul", DType: dtype.Float32, Status: accelerator.CoverageReference, Tolerance: accelerator.Tolerance{Relative: -1}},
		{Operator: "equal", DType: dtype.Int32, Status: accelerator.CoverageReference, Tolerance: accelerator.Tolerance{ULPs: 1}},
	}
	for _, entry := range invalid {
		wantError(t, entry.Validate(), errs.ErrInvalidArgument)
	}
	wantError(t, accelerator.CoverageEntry{
		Operator: "matmul",
		DType:    dtype.Invalid,
		Status:   accelerator.CoverageReference,
	}.Validate(), errs.ErrUnsupportedDType)
}

func TestCoverageMatrix(t *testing.T) {
	var nilMatrix *accelerator.CoverageMatrix
	wantError(t, nilMatrix.Declare(accelerator.CoverageEntry{}), errs.ErrInvalidArgument)
	if _, ok := nilMatrix.Lookup("matmul", dtype.Float32); ok {
		t.Fatal("nil matrix reported a lookup")
	}
	if nilMatrix.Entries() != nil {
		t.Fatal("nil matrix returned entries")
	}

	matrix := accelerator.NewCoverageMatrix()
	if len(matrix.Entries()) != 0 {
		t.Fatal("new matrix is not empty")
	}
	first := accelerator.CoverageEntry{
		Operator:  "matmul",
		DType:     dtype.Float16,
		Status:    accelerator.CoverageExperimental,
		Tolerance: accelerator.Tolerance{Absolute: 1e-3},
	}
	second := accelerator.CoverageEntry{
		Operator: "matmul",
		DType:    dtype.Float32,
		Status:   accelerator.CoverageParityVerified,
	}
	third := accelerator.CoverageEntry{
		Operator: "add",
		DType:    dtype.Int8,
		Status:   accelerator.CoverageUnsupported,
	}
	for _, entry := range []accelerator.CoverageEntry{first, second, third} {
		if err := matrix.Declare(entry); err != nil {
			t.Fatal(err)
		}
	}
	wantError(t, matrix.Declare(first), errs.ErrInvalidState)

	got, ok := matrix.Lookup("matmul", dtype.Float32)
	if !ok || got.Status != accelerator.CoverageParityVerified {
		t.Fatalf("Lookup() = %+v, %v", got, ok)
	}
	if _, ok := matrix.Lookup("missing", dtype.Float32); ok {
		t.Fatal("missing entry reported as present")
	}

	entries := matrix.Entries()
	wantOrder := []accelerator.CoverageEntry{third, first, second}
	for index := range wantOrder {
		if entries[index] != wantOrder[index] {
			t.Fatalf("Entries()[%d] = %+v, want %+v", index, entries[index], wantOrder[index])
		}
	}
}

func TestCoverageMatrixBoundedConcurrency(t *testing.T) {
	matrix := accelerator.NewCoverageMatrix()
	const workers = 8
	var wg sync.WaitGroup
	failures := make(chan error, workers)
	for index := 0; index < workers; index++ {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			operator := accelerator.Operator(fmt.Sprintf("op-%d", index))
			entry := accelerator.CoverageEntry{
				Operator: operator,
				DType:    dtype.Float32,
				Status:   accelerator.CoverageExperimental,
			}
			if err := matrix.Declare(entry); err != nil {
				failures <- err
				return
			}
			if _, ok := matrix.Lookup(operator, dtype.Float32); !ok {
				failures <- errs.ErrInvalidState
			}
		}(index)
	}
	wg.Wait()
	close(failures)
	for err := range failures {
		t.Error(err)
	}
	if got := len(matrix.Entries()); got != workers {
		t.Fatalf("entries = %d, want %d", got, workers)
	}
}

func TestCoverageMatrixEntryLimit(t *testing.T) {
	matrix := accelerator.NewCoverageMatrix()
	for index := 0; index < 4096; index++ {
		entry := accelerator.CoverageEntry{
			Operator: accelerator.Operator(fmt.Sprintf("op-%04d", index)),
			DType:    dtype.Float32,
			Status:   accelerator.CoverageReference,
		}
		if err := matrix.Declare(entry); err != nil {
			t.Fatalf("declare %d: %v", index, err)
		}
	}
	overflow := accelerator.CoverageEntry{
		Operator: "op-overflow",
		DType:    dtype.Float32,
		Status:   accelerator.CoverageReference,
	}
	wantError(t, matrix.Declare(overflow), errs.ErrInvalidState)
}
