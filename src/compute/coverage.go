// Package compute defines backend-independent kernel contracts. This file
// implements the CPU compute coverage matrix: a data-safe declaration of which
// operation/dtype/layout combinations each backend supports, for documentation,
// dispatch precondition checking, and differential test selection.
//
// Coverage statuses mirror accelerator.CoverageStatus but live in this package
// to avoid an import cycle: unsupported, reference, experimental, and
// parity-verified. The matrix contains no tensor data or model parameters.
package compute

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CoverageStatusCPU distinguishes support level for one operation/dtype/layout
// backend entry. It is metadata, not proof of an implementation.
type CoverageStatusCPU uint8

const (
	CoverageCPUInvalid CoverageStatusCPU = iota
	CoverageCPUUnsupported
	CoverageCPUReference
	CoverageCPUExperimental
	CoverageCPUParityVerified
)

// Valid reports whether the status is declared.
func (s CoverageStatusCPU) Valid() bool {
	return s >= CoverageCPUUnsupported && s <= CoverageCPUParityVerified
}

func (s CoverageStatusCPU) String() string {
	switch s {
	case CoverageCPUInvalid:
		return "invalid"
	case CoverageCPUUnsupported:
		return "unsupported"
	case CoverageCPUReference:
		return "reference"
	case CoverageCPUExperimental:
		return "experimental"
	case CoverageCPUParityVerified:
		return "parity-verified"
	default:
		return "invalid"
	}
}

// CoverageEntryCPU describes one operation/dtype/layout/backend entry.
type CoverageEntryCPU struct {
	Operation string
	DType     dtype.DType
	Layout    tensor.Layout
	Backend   BackendKind
	Status    CoverageStatusCPU
	Reason    string // human-readable, data-safe reason
}

// Validate checks the entry.
func (e CoverageEntryCPU) Validate() error {
	if strings.TrimSpace(e.Operation) == "" {
		return fmt.Errorf("%w: operation is required", errs.ErrInvalidArgument)
	}
	if !e.DType.Valid() {
		return fmt.Errorf("%w: %d", errs.ErrUnsupportedDType, e.DType)
	}
	if !e.Layout.Valid() {
		return errs.ErrInvalidLayout
	}
	if !e.Backend.Valid() {
		return fmt.Errorf("%w: backend kind %d", errs.ErrInvalidArgument, e.Backend)
	}
	if !e.Status.Valid() {
		return fmt.Errorf("%w: coverage status %d", errs.ErrInvalidArgument, e.Status)
	}
	return nil
}

// CoverageEntryCPUKey identifies one operation/dtype/layout/backend entry.
type CoverageEntryCPUKey struct {
	Operation string
	DType     dtype.DType
	Layout    tensor.Layout
	Backend   BackendKind
}

// CoverageMatrixCPU is a concurrency-safe declaration of CPU compute coverage.
// Declarations are metadata, not execution proof.
type CoverageMatrixCPU struct {
	mu      sync.RWMutex
	entries map[CoverageEntryCPUKey]CoverageEntryCPU
	order   []CoverageEntryCPUKey
}

// NewCoverageMatrixCPU returns an empty coverage matrix.
func NewCoverageMatrixCPU() *CoverageMatrixCPU {
	return &CoverageMatrixCPU{entries: make(map[CoverageEntryCPUKey]CoverageEntryCPU)}
}

// Declare adds or rejects one coverage entry. Duplicate keys are rejected so
// precedence never depends on declaration order.
func (m *CoverageMatrixCPU) Declare(entry CoverageEntryCPU) error {
	if m == nil {
		return errs.ErrInvalidArgument
	}
	if err := entry.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	key := CoverageEntryCPUKey{Operation: entry.Operation, DType: entry.DType, Layout: entry.Layout, Backend: entry.Backend}
	if m.entries == nil {
		m.entries = make(map[CoverageEntryCPUKey]CoverageEntryCPU)
	}
	if _, ok := m.entries[key]; ok {
		return fmt.Errorf("%w: duplicate coverage %s %s %s %v", errs.ErrInvalidState, entry.Operation, entry.DType, entry.Layout, entry.Backend)
	}
	m.entries[key] = entry
	m.order = append(m.order, key)
	return nil
}

// Lookup returns one declared entry. A missing entry is not treated as
// unsupported by inference; callers may declare CoverageCPUUnsupported explicitly.
func (m *CoverageMatrixCPU) Lookup(operation string, dt dtype.DType, layout tensor.Layout, backend BackendKind) (CoverageEntryCPU, bool) {
	if m == nil {
		return CoverageEntryCPU{}, false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	entry, ok := m.entries[CoverageEntryCPUKey{Operation: operation, DType: dt, Layout: layout, Backend: backend}]
	return entry, ok
}

// Entries returns a sorted snapshot of declared entries.
func (m *CoverageMatrixCPU) Entries() []CoverageEntryCPU {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]CoverageEntryCPU, 0, len(m.order))
	for _, key := range m.order {
		out = append(out, m.entries[key])
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Operation != out[j].Operation {
			return strings.Compare(out[i].Operation, out[j].Operation) < 0
		}
		if out[i].DType != out[j].DType {
			return out[i].DType < out[j].DType
		}
		if out[i].Layout != out[j].Layout {
			return strings.Compare(out[i].Layout.String(), out[j].Layout.String()) < 0
		}
		return out[i].Backend < out[j].Backend
	})
	return out
}

// DefaultCPUCoverage returns the initial coverage matrix for CPU compute backends.
//
// Reference backend: all declared operations at CoverageCPUReference for
// float16/bfloat16/float32/float64 contiguous. Float16/BFloat16 memakai
// akumulasi float64 dan pembulatan round-to-nearest-even ke dtype storage.
// No implicit dtype promotion; integer and complex are unsupported.
//
// SIMD backend (opt-in, GOEXPERIMENT=simd): contiguous float32/float64
// add/sub/mul only at CoverageCPUExperimental. Strided layouts, other dtypes
// and operations stay on the scalar backend.
//
// OpenBLAS backend (opt-in, gotorch_blas tag): contiguous float32/float64
// rank-2 matmul at CoverageCPUExperimental. Other operations unsupported.
//
// All entries default to CoverageCPUUnsupported when not declared.
func DefaultCPUCoverage() *CoverageMatrixCPU {
	m := NewCoverageMatrixCPU()
	declare := func(op string, dt dtype.DType, layout tensor.Layout, backend BackendKind, status CoverageStatusCPU, reason string) {
		if err := m.Declare(CoverageEntryCPU{
			Operation: op, DType: dt, Layout: layout, Backend: backend,
			Status: status, Reason: reason,
		}); err != nil {
			panic(fmt.Sprintf("compute: default coverage declare %v: %v", op, err))
		}
	}

	refOps := []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpExp, OpLog, OpReLU, OpAbs, OpSqrt, OpSigmoid, OpTanh, OpGt, OpLt, OpEq, OpMax, OpMin, OpSum, OpMean, OpSumAxes, OpMeanAxes, OpMatMul, OpConcat, OpStack, OpSplit, OpWhere, OpGather, OpScatter, OpFusedAddRelu, OpFusedAddSigmoid, OpFusedAddAdd, OpFusedMulAdd, OpFusedMulMul, OpFusedElementwiseChain, OpFusedSigmoidMul, OpFusedMatMulRelu, OpLayerNorm, OpFusedLayerNormMatMul, OpTranspose, OpReshape, OpConv2D, OpSoftmax}
	refDtypes := []dtype.DType{dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64}
	for _, op := range refOps {
		for _, dt := range refDtypes {
			declare(op, dt, tensor.LayoutContiguous, BackendReference, CoverageCPUReference,
				"pure go scalar reference; strided inputs accepted; contiguous output required; deterministic row-major traversal")
		}
	}

	// SIMD: backend object operations, contiguous, float32/float64,
	// experimental (TASK_48: declarations aligned with the registry's
	// Supports-based selection so inspect snapshots match actual dispatch;
	// every declared op is differential-tested against the reference).
	simdOps := []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpReLU, OpExp, OpLog, OpSum, OpMean}
	simdDtypes := []dtype.DType{dtype.Float32, dtype.Float64}
	for _, op := range simdOps {
		for _, dt := range simdDtypes {
			declare(op, dt, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
				"opt-in GOEXPERIMENT=simd; requires AVX2 (amd64) or ASIMD (arm64); scalar fallback otherwise")
		}
	}
	declare(OpMatMul, dtype.Float32, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"rank-2 contiguous matmul via backend kernels; OpenBLAS takes precedence when configured; scalar fallback below 32 output elements")
	declare(OpMatMul, dtype.Float64, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"rank-2 contiguous matmul via backend kernels; OpenBLAS takes precedence when configured; scalar fallback below 32 output elements")
	// Fused add+relu (T49.1 butir 2): single-pass relu(a+b) untuk input
	// kontigu berbentuk sama; broadcast dan strided tetap pada reference.
	declare(OpFusedAddRelu, dtype.Float32, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"opt-in GOEXPERIMENT=simd; single-pass relu(a+b); contiguous same-shape inputs only; scalar fallback below 32 elements")
	declare(OpFusedAddRelu, dtype.Float64, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"opt-in GOEXPERIMENT=simd; single-pass relu(a+b); contiguous same-shape inputs only; scalar fallback below 32 elements")
	// Conv2D (T49.3/T49.1 butir 2): subset terdeklarasi NCHW kontigu, f32/f64,
	// stride (1,1), dilation (1,1), padding/groups bebas; mode lain ke reference.
	declare(OpConv2D, dtype.Float32, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"opt-in GOEXPERIMENT=simd; NCHW contiguous, stride (1,1), dilation (1,1), free padding/groups; other modes fall back to reference")
	declare(OpConv2D, dtype.Float64, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"opt-in GOEXPERIMENT=simd; NCHW contiguous, stride (1,1), dilation (1,1), free padding/groups; other modes fall back to reference")
	// Fused add+sigmoid (T49.1 butir 2): satu lintasan SIMD sigmoid(a+b)
	// untuk input kontigu berbentuk sama.
	declare(OpFusedAddSigmoid, dtype.Float32, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"opt-in GOEXPERIMENT=simd; single-pass sigmoid(a+b); contiguous same-shape inputs only")
	declare(OpFusedAddSigmoid, dtype.Float64, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
		"opt-in GOEXPERIMENT=simd; single-pass sigmoid(a+b); contiguous same-shape inputs only")
	// Fused aritmetika tiga input (T49.1 butir 2): satu lintasan SIMD untuk
	// add_add, mul_add, mul_mul, elementwise_chain; kontigu same-shape.
	for _, op := range []string{OpFusedAddAdd, OpFusedMulAdd, OpFusedMulMul, OpFusedElementwiseChain} {
		declare(op, dtype.Float32, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
			"opt-in GOEXPERIMENT=simd; single-pass fused arithmetic; contiguous same-shape inputs only")
		declare(op, dtype.Float64, tensor.LayoutContiguous, BackendSIMD, CoverageCPUExperimental,
			"opt-in GOEXPERIMENT=simd; single-pass fused arithmetic; contiguous same-shape inputs only")
	}

	// OpenBLAS: matmul only, contiguous, float32/float64, experimental.
	declare(OpMatMul, dtype.Float32, tensor.LayoutContiguous, BackendBLAS, CoverageCPUExperimental,
		"opt-in gotorch_blas tag; rank-2 CBLAS SGEMM; staged storage; thread-budget capped")
	declare(OpMatMul, dtype.Float64, tensor.LayoutContiguous, BackendBLAS, CoverageCPUExperimental,
		"opt-in gotorch_blas tag; rank-2 CBLAS DGEMM; staged storage; thread-budget capped")

	return m
}

var _ = strings.Compare
