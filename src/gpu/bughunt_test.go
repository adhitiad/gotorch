package gpu_test

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
)

// Bug hunt F6: Resolve pada PrecisionPolicy nil harus error, bukan panic.
func TestBughuntPrecisionResolveNilPolicy(t *testing.T) {
	var p *gpu.PrecisionPolicy
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("Resolve on nil policy panicked: %v", r)
		}
	}()
	if _, err := p.Resolve(dtype.Float32, false); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Resolve err=%v, want ErrInvalidArgument", err)
	}
}
