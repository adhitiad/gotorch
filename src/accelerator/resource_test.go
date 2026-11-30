package accelerator_test

import (
	"sync"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestResourceValidation(t *testing.T) {
	limits := accelerator.ResourceLimits{MaxBytes: 1024, MaxBuffers: 4, MaxOperations: 4}
	if err := limits.Validate(); err != nil {
		t.Fatalf("Validate() = %v, want nil", err)
	}
	if err := (accelerator.ResourceUsage{Bytes: 16, Buffers: 1, Operations: 1}).Validate(); err != nil {
		t.Fatalf("usage Validate() = %v", err)
	}
	if err := (accelerator.ResourceRequest{}).Validate(); err != nil {
		t.Fatalf("zero request Validate() = %v", err)
	}

	invalidLimits := []accelerator.ResourceLimits{
		{},
		{MaxBytes: -1, MaxBuffers: 1, MaxOperations: 1},
		{MaxBytes: 1, MaxBuffers: 0, MaxOperations: 1},
		{MaxBytes: 1, MaxBuffers: 1, MaxOperations: 0},
		{MaxBytes: 64<<30 + 1, MaxBuffers: 1, MaxOperations: 1},
	}
	for _, candidate := range invalidLimits {
		wantError(t, candidate.Validate(), errs.ErrInvalidArgument)
	}

	invalidRequests := []accelerator.ResourceRequest{
		{Bytes: -1},
		{Buffers: -1},
		{Operations: -1},
		{Bytes: 64<<30 + 1},
	}
	for _, request := range invalidRequests {
		wantError(t, request.Validate(), errs.ErrInvalidArgument)
	}

	invalidUsage := []accelerator.ResourceUsage{
		{Bytes: -1},
		{Buffers: -1},
		{Operations: -1},
		{Buffers: 4097},
	}
	for _, usage := range invalidUsage {
		wantError(t, usage.Validate(), errs.ErrInvalidArgument)
	}
}

func TestBudgetReserveRelease(t *testing.T) {
	if _, err := accelerator.NewBudget(accelerator.ResourceLimits{}); err == nil {
		t.Fatal("NewBudget(invalid) = nil, want error")
	}
	budget, err := accelerator.NewBudget(accelerator.ResourceLimits{MaxBytes: 1024, MaxBuffers: 2, MaxOperations: 2})
	if err != nil {
		t.Fatal(err)
	}
	request := accelerator.ResourceRequest{Bytes: 512, Buffers: 1, Operations: 1}
	if err := budget.Reserve(request); err != nil {
		t.Fatal(err)
	}
	if got := budget.Usage(); got != (accelerator.ResourceUsage{Bytes: 512, Buffers: 1, Operations: 1}) {
		t.Fatalf("Usage() = %+v", got)
	}
	if err := budget.Reserve(request); err != nil {
		t.Fatalf("reserve to exact limit: %v", err)
	}
	if got := budget.Usage(); got != (accelerator.ResourceUsage{Bytes: 1024, Buffers: 2, Operations: 2}) {
		t.Fatalf("Usage() at limit = %+v", got)
	}
	wantError(t, budget.Reserve(accelerator.ResourceRequest{Bytes: 1, Buffers: 1, Operations: 1}), accelerator.ErrAllocationLimit)
	wantError(t, budget.Release(accelerator.ResourceRequest{Bytes: 1025}), errs.ErrInvalidState)
	if err := budget.Release(request); err != nil {
		t.Fatal(err)
	}
	if err := budget.Release(request); err != nil {
		t.Fatal(err)
	}
	if got := budget.Usage(); got.Bytes != 0 || got.Buffers != 0 || got.Operations != 0 {
		t.Fatalf("Usage() after release = %+v", got)
	}

	var nilBudget *accelerator.Budget
	wantError(t, nilBudget.Reserve(request), errs.ErrInvalidArgument)
	wantError(t, nilBudget.Release(request), errs.ErrInvalidArgument)
	if got := nilBudget.Usage(); got != (accelerator.ResourceUsage{}) {
		t.Fatalf("nil budget Usage() = %+v", got)
	}
	if got := nilBudget.Limits(); got != (accelerator.ResourceLimits{}) {
		t.Fatalf("nil budget Limits() = %+v", got)
	}
}

func TestBudgetBoundedConcurrentReserve(t *testing.T) {
	budget, err := accelerator.NewBudget(accelerator.ResourceLimits{MaxBytes: 64, MaxBuffers: 64, MaxOperations: 64})
	if err != nil {
		t.Fatal(err)
	}
	const workers = 32
	var wg sync.WaitGroup
	var accepted atomic.Int32
	failures := make(chan error, workers)
	for index := 0; index < workers; index++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			err := budget.Reserve(accelerator.ResourceRequest{Bytes: 4, Buffers: 1, Operations: 1})
			if err == nil {
				accepted.Add(1)
				return
			}
			failures <- err
		}()
	}
	wg.Wait()
	close(failures)
	for err := range failures {
		wantError(t, err, accelerator.ErrAllocationLimit)
	}
	if got := accepted.Load(); got != 16 {
		t.Fatalf("accepted reservations = %d, want 16", got)
	}
	usage := budget.Usage()
	if usage.Bytes != 64 || usage.Buffers != 16 || usage.Operations != 16 {
		t.Fatalf("usage = %+v", usage)
	}
}
