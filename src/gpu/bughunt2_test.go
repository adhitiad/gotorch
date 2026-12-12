package gpu

import (
	"errors"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

// Regression sesi bug-hunt 2026-12-12 (domain kecil #2/#3): zero-value
// DeviceTensor tidak boleh panic nil-deref, dan ctx nil pada entry kernel
// harus menjadi error.
func TestDeviceTensorZeroValueNoPanic(t *testing.T) {
	var b DeviceTensor
	if got := b.Size(); got != 0 {
		t.Fatalf("zero Size=%d, want 0", got)
	}
	if _, err := b.ReadAt(make([]byte, 1), 0); err == nil {
		t.Fatal("zero ReadAt harus error")
	}
	if _, err := b.WriteAt([]byte{1}, 0); err == nil {
		t.Fatal("zero WriteAt harus error")
	}
}

func TestKernelNilContextRejected(t *testing.T) {
	k := NewKernelSet()
	if err := k.Elementwise(nil, "add", 0, nil, shape.Shape{}, nil, shape.Shape{}, nil, shape.Shape{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Elementwise ctx nil err=%v", err)
	}
}

func TestPrecisionPolicyConcurrentUse(t *testing.T) {
	p := NewPrecisionPolicy()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				_ = p.SupportedComputeDTypes()
				_, _ = p.Resolve(0, false)
			}
		}()
	}
	wg.Wait()
}
