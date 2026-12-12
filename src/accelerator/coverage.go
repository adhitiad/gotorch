package accelerator

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

const (
	maxOperatorBytes            = 64
	maxCoverageEntries          = 4096
	maxAbsoluteTolerance        = 1e12
	maxRelativeTolerance        = 1.0
	maxULPTolerance      uint32 = 4096
)

// Operator names one compute operation using the same token convention as
// compute.KernelSpec.Operation. It is metadata, not proof of an implementation.
type Operator string

// Valid reports whether the operator token is bounded and well-formed.
func (o Operator) Valid() bool { return validToken(string(o), maxOperatorBytes) }

func (o Operator) String() string { return string(o) }

// Validate returns a contextual error for an invalid operator token.
func (o Operator) Validate() error {
	if !o.Valid() {
		return fmt.Errorf("%w: operator %q", errs.ErrInvalidArgument, string(o))
	}
	return nil
}

// Tolerance defines numerical parity bounds against the Pure Go reference.
// Zero values mean exact equality. Complex values are compared component-wise.
type Tolerance struct {
	Absolute float64
	Relative float64
	ULPs     uint32
}

// Valid rejects NaN, negative, or excessive tolerance values.
func (t Tolerance) Valid() bool {
	return finiteNonNegative(t.Absolute) && t.Absolute <= maxAbsoluteTolerance &&
		finiteNonNegative(t.Relative) && t.Relative <= maxRelativeTolerance &&
		t.ULPs <= maxULPTolerance
}

func (t Tolerance) String() string {
	return fmt.Sprintf("abs=%g rel=%g ulps=%d", t.Absolute, t.Relative, t.ULPs)
}

// Exact reports whether the tolerance requires bitwise-equivalent values for
// finite inputs.
func (t Tolerance) Exact() bool { return t.Absolute == 0 && t.Relative == 0 && t.ULPs == 0 }

// Validate returns a contextual error for an invalid tolerance.
func (t Tolerance) Validate() error {
	if !t.Valid() {
		return fmt.Errorf("%w: tolerance %s", errs.ErrInvalidArgument, t)
	}
	return nil
}

// Accepts reports whether actual is within tolerance of the reference value.
// NaN matches only NaN, and infinities must have the same sign.
func (t Tolerance) Accepts(actual, reference float64) bool {
	if math.IsNaN(actual) || math.IsNaN(reference) {
		return math.IsNaN(actual) && math.IsNaN(reference)
	}
	if math.IsInf(actual, 0) || math.IsInf(reference, 0) {
		return actual == reference
	}
	if actual == reference {
		return true
	}
	absolute := math.Abs(actual - reference)
	allowed := t.Absolute + t.Relative*math.Abs(reference)
	if absolute <= allowed {
		return true
	}
	return t.ULPs > 0 && ulpDistance(actual, reference) <= uint64(t.ULPs)
}

// CoverageStatus distinguishes a declared gap from an advertised accelerator
// path and a path that has passed parity verification.
type CoverageStatus uint8

const (
	CoverageInvalid CoverageStatus = iota
	CoverageUnsupported
	CoverageReference
	CoverageExperimental
	CoverageParityVerified
)

// Valid reports whether the coverage status is declared.
func (s CoverageStatus) Valid() bool { return s >= CoverageUnsupported && s <= CoverageParityVerified }

func (s CoverageStatus) String() string {
	switch s {
	case CoverageUnsupported:
		return "unsupported"
	case CoverageReference:
		return "reference"
	case CoverageExperimental:
		return "experimental"
	case CoverageParityVerified:
		return "parity-verified"
	default:
		return "invalid"
	}
}

// CoverageEntry describes one operator/dtype pair. A verified status is a
// claim by the declaring backend; P14-006 defines the contract tests that
// must substantiate it.
type CoverageEntry struct {
	Operator  Operator
	DType     dtype.DType
	Status    CoverageStatus
	Tolerance Tolerance
}

// Validate checks the operator, dtype, status and tolerance combination.
func (e CoverageEntry) Validate() error {
	if err := e.Operator.Validate(); err != nil {
		return err
	}
	if !e.DType.Valid() {
		return fmt.Errorf("%w: %d", errs.ErrUnsupportedDType, e.DType)
	}
	if !e.Status.Valid() {
		return fmt.Errorf("%w: coverage status %d", errs.ErrInvalidArgument, e.Status)
	}
	if err := e.Tolerance.Validate(); err != nil {
		return err
	}
	if !e.DType.IsFloat() && !e.DType.IsComplex() && !e.Tolerance.Exact() {
		return fmt.Errorf("%w: %s %s requires exact tolerance",
			errs.ErrInvalidArgument, e.Operator, e.DType)
	}
	return nil
}

// CoverageMatrix is an independent, concurrency-safe declaration of
// operator/dtype coverage. Declarations are metadata, not execution proof.
type CoverageMatrix struct {
	mu      sync.RWMutex
	entries map[CoverageEntryKey]CoverageEntry
	order   []CoverageEntryKey
}

// CoverageEntryKey identifies one operator/dtype pair.
type CoverageEntryKey struct {
	Operator Operator
	DType    dtype.DType
}

// NewCoverageMatrix returns an empty matrix. No accelerator capability is
// implied by an empty declaration.
func NewCoverageMatrix() *CoverageMatrix { return &CoverageMatrix{} }

// Declare adds or rejects one coverage entry. Duplicate keys are rejected so
// precedence never depends on declaration order.
func (m *CoverageMatrix) Declare(entry CoverageEntry) error {
	if m == nil {
		return errs.ErrInvalidArgument
	}
	if err := entry.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	key := CoverageEntryKey{Operator: entry.Operator, DType: entry.DType}
	if m.entries == nil {
		m.entries = make(map[CoverageEntryKey]CoverageEntry)
	}
	if _, ok := m.entries[key]; ok {
		return fmt.Errorf("%w: duplicate coverage %s %s", errs.ErrInvalidState, entry.Operator, entry.DType)
	}
	if len(m.entries) >= maxCoverageEntries {
		return fmt.Errorf("%w: coverage entry limit %d reached", errs.ErrInvalidState, maxCoverageEntries)
	}
	m.entries[key] = entry
	m.order = append(m.order, key)
	return nil
}

// Lookup returns one declared entry. A missing entry is not treated as
// unsupported by inference; callers may declare CoverageUnsupported explicitly.
func (m *CoverageMatrix) Lookup(operator Operator, d dtype.DType) (CoverageEntry, bool) {
	if m == nil {
		return CoverageEntry{}, false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	entry, ok := m.entries[CoverageEntryKey{Operator: operator, DType: d}]
	return entry, ok
}

// Entries returns a sorted snapshot of declared entries.
func (m *CoverageMatrix) Entries() []CoverageEntry {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]CoverageEntry, 0, len(m.order))
	for _, key := range m.order {
		out = append(out, m.entries[key])
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Operator != out[j].Operator {
			return strings.Compare(string(out[i].Operator), string(out[j].Operator)) < 0
		}
		return out[i].DType < out[j].DType
	})
	return out
}

// Clone returns an independent copy of the matrix. Nil receiver clones to nil.
func (m *CoverageMatrix) Clone() *CoverageMatrix {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := &CoverageMatrix{
		entries: make(map[CoverageEntryKey]CoverageEntry, len(m.entries)),
		order:   append([]CoverageEntryKey(nil), m.order...),
	}
	for key, entry := range m.entries {
		out.entries[key] = entry
	}
	return out
}

func finiteNonNegative(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0
}

func ulpDistance(a, b float64) uint64 {
	left, right := orderedBits(a), orderedBits(b)
	if left >= right {
		return left - right
	}
	return right - left
}

func orderedBits(value float64) uint64 {
	bits := math.Float64bits(value)
	if bits&(1<<63) != 0 {
		return ^bits
	}
	return bits | (1 << 63)
}
