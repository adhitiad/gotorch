package gpu

import (
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// PrecisionSpec declares one supported GPU compute dtype and the numerical
// parity bound that applies when a backend executes it. Zero tolerance means
// exact equality; complex values are compared component-wise.
type PrecisionSpec struct {
	ComputeDType dtype.DType
	MasterDType  dtype.DType
	Tolerance    accelerator.Tolerance
}

// PrecisionDecision is the resolved mixed-precision outcome for one compute
// dtype. Supported is false when the policy declares no entry for the compute
// dtype; callers must fail explicitly instead of assuming CPU fallback.
type PrecisionDecision struct {
	Supported          bool
	ComputeDType       dtype.DType
	MasterWeightsDType dtype.DType
	Tolerance          accelerator.Tolerance
	MixedPrecision     bool
}

// PrecisionPolicy declares the supported GPU compute dtype set and the
// mixed-precision rules for the opt-in reference path. Declarations are policy
// only; they do not claim that a GPU backend executed a kernel.
type PrecisionPolicy struct {
	mu             sync.RWMutex
	mixedPrecision bool
	specs          map[dtype.DType]PrecisionSpec
}

// NewPrecisionPolicy returns a policy without supported compute dtypes and
// with mixed precision disabled. Resolving any compute dtype is rejected with
// errs.ErrUnsupportedDType until a dtype is declared.
func NewPrecisionPolicy() *PrecisionPolicy {
	return &PrecisionPolicy{specs: make(map[dtype.DType]PrecisionSpec)}
}

// AllowMixedPrecision sets whether a supported compute dtype may run with
// master weights in a different dtype. Mixed precision requires a distinct
// floating-point master weights dtype for every declared compute dtype.
func (p *PrecisionPolicy) AllowMixedPrecision(enabled bool) error {
	if p == nil {
		return errs.ErrInvalidArgument
	}
	p.mu.Lock()
	p.mixedPrecision = enabled
	p.mu.Unlock()
	return nil
}

// Declare adds one supported compute dtype with its parity tolerance. When
// mixed precision is enabled, MasterDType must name a distinct floating-point or
// complex master weights dtype.
func (p *PrecisionPolicy) Declare(spec PrecisionSpec) error {
	if p == nil {
		return errs.ErrInvalidArgument
	}
	if !spec.ComputeDType.Valid() {
		return fmt.Errorf("%w: compute dtype %s", errs.ErrUnsupportedDType, spec.ComputeDType)
	}
	if err := spec.Tolerance.Validate(); err != nil {
		return fmt.Errorf("%w: tolerance %s", errs.ErrInvalidArgument, spec.Tolerance)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.mixedPrecision {
		if !spec.MasterDType.Valid() || spec.MasterDType == spec.ComputeDType ||
			(!spec.MasterDType.IsFloat() && !spec.MasterDType.IsComplex()) {
			return fmt.Errorf("%w: mixed precision master weights dtype %s for compute dtype %s",
				errs.ErrInvalidArgument, spec.MasterDType, spec.ComputeDType)
		}
	}
	if p.specs == nil {
		p.specs = make(map[dtype.DType]PrecisionSpec)
	}
	p.specs[spec.ComputeDType] = spec
	return nil
}

// SupportedComputeDTypes returns the declared compute dtypes in ascending order.
func (p *PrecisionPolicy) SupportedComputeDTypes() []dtype.DType {
	if p == nil {
		return nil
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	if len(p.specs) == 0 {
		return nil
	}
	out := make([]dtype.DType, 0, len(p.specs))
	for computeDType := range p.specs {
		out = append(out, computeDType)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// Resolve resolves one compute dtype against the mixed-precision setting. It
// returns an unsupported decision and errs.ErrUnsupportedDType when no policy
// entry covers the compute dtype, and errs.ErrInvalidArgument when mixed
// precision is requested but not permitted.
func (p *PrecisionPolicy) Resolve(computeDType dtype.DType, mixed bool) (PrecisionDecision, error) {
	decision := PrecisionDecision{MixedPrecision: mixed}
	if p == nil {
		return decision, fmt.Errorf("%w: nil precision policy", errs.ErrInvalidArgument)
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	spec, ok := p.specs[computeDType]
	if !ok || !spec.ComputeDType.Valid() {
		return decision, fmt.Errorf("%w: compute dtype %s", errs.ErrUnsupportedDType, computeDType)
	}
	if mixed {
		if !p.mixedPrecision {
			return decision, fmt.Errorf("%w: mixed precision for compute dtype %s is disabled", errs.ErrInvalidArgument, computeDType)
		}
		if !spec.MasterDType.Valid() || spec.MasterDType == spec.ComputeDType ||
			(!spec.MasterDType.IsFloat() && !spec.MasterDType.IsComplex()) {
			return decision, fmt.Errorf("%w: mixed precision master weights dtype %s for compute dtype %s",
				errs.ErrInvalidArgument, spec.MasterDType, computeDType)
		}
		decision.MasterWeightsDType = spec.MasterDType
	} else {
		decision.MasterWeightsDType = spec.ComputeDType
	}
	decision.ComputeDType = spec.ComputeDType
	decision.Tolerance = spec.Tolerance
	decision.Supported = true
	return decision, nil
}
