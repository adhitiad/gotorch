package compiler

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// FusionShapeRule menyatakan aturan shape yang harus dipenuhi pasangan node
// agar fusion legal ketika metadata shape diketahui.
type FusionShapeRule string

const (
	// FusionShapeElementwise menuntut semua input eksternal dan nilai
	// internal yang metadata-nya diketahui berbentuk identik.
	FusionShapeElementwise FusionShapeRule = "elementwise_same_shape"
	// FusionShapeMatMulRank2 menuntut input matmul minimal rank-2 dengan
	// dimensi dalam yang cocok, dimensi batch yang broadcast-compatible,
	// dan output yang konsisten dengan aturan matmul batched. Nama rule
	// dipertahankan demi kompatibilitas; semantiknya mencakup batched.
	FusionShapeMatMulRank2 FusionShapeRule = "matmul_rank2"
	// FusionShapePassthrough tidak menuntut batasan shape tambahan.
	FusionShapePassthrough FusionShapeRule = "passthrough"
	// FusionShapeLayerNormMatMul menuntut pola layer_norm+matmul rank-2:
	// x [baris, fitur], gamma/beta [fitur], bobot [fitur, keluar].
	FusionShapeLayerNormMatMul FusionShapeRule = "layer_norm_matmul_rank2"
)

// Valid melaporkan apakah rule shape dikenal.
func (r FusionShapeRule) Valid() bool {
	switch r {
	case FusionShapeElementwise, FusionShapeMatMulRank2, FusionShapePassthrough, FusionShapeLayerNormMatMul:
		return true
	default:
		return false
	}
}

func (r FusionShapeRule) String() string { return string(r) }

// Prioritas seleksi pola fusion. Nilai lebih kecil dipilih lebih dulu saat
// beberapa pasangan legal bersaing dalam satu scan fusion.
const (
	// FusionPriorityElementwise adalah prioritas rantai elementwise dan
	// aktivasi (add/mul berantai dan add+relu): pola ini diprioritaskan.
	FusionPriorityElementwise = 1
	// FusionPriorityDeferred adalah prioritas pola yang dievaluasi belakangan
	// (matmul+relu sampai kernel tereksekusinya terbukti pada semua jalur).
	FusionPriorityDeferred = 2
	// FusionPriorityUnspecified adalah prioritas yang dinormalisasi registry
	// untuk pola tanpa prioritas eksplisit: paling belakangan.
	FusionPriorityUnspecified = 100
)

// FusionPattern mendeskripsikan satu pola fusion pasangan terurut beserta
// op hasil fusion dan urutan dekomposisinya menjadi op primitif. Pola adalah
// metadata yang dapat didaftarkan secara ekstensibel; menambah pola baru
// tidak memerlukan cabang kondisional baru di kode fusion.
type FusionPattern struct {
	ID           string
	First        OpType
	Second       OpType
	FusedOp      OpType
	Kind         FusionKind
	ShapeRule    FusionShapeRule
	DecomposesTo []OpType
	// Priority adalah urutan seleksi antar-pola (lebih kecil lebih dulu).
	// Nol dinormalisasi registry menjadi FusionPriorityUnspecified.
	Priority int
}

// Validate memeriksa kelengkapan pola: identitas valid, semua op terdaftar,
// dan dekomposisi tidak sirkular.
func (p FusionPattern) Validate() error {
	if !validPassToken(p.ID) {
		return fmt.Errorf("%w: fusion pattern id %q is invalid", errs.ErrInvalidArgument, p.ID)
	}
	for _, field := range []struct {
		name string
		op   OpType
	}{
		{"first", p.First}, {"second", p.Second}, {"fused", p.FusedOp},
	} {
		if _, ok := LookupOpSchema(field.op); !ok {
			return fmt.Errorf("%w: fusion pattern %s %s op %q is not registered", errs.ErrInvalidArgument, p.ID, field.name, string(field.op))
		}
	}
	if p.Priority < 0 {
		return fmt.Errorf("%w: fusion pattern %s priority %d must not be negative", errs.ErrInvalidArgument, p.ID, p.Priority)
	}
	if p.Kind == FusionKindUnknown {
		return fmt.Errorf("%w: fusion pattern %s kind must be classified", errs.ErrInvalidArgument, p.ID)
	}
	if !p.ShapeRule.Valid() {
		return fmt.Errorf("%w: fusion pattern %s shape rule %q is invalid", errs.ErrInvalidArgument, p.ID, string(p.ShapeRule))
	}
	if len(p.DecomposesTo) < 2 {
		return fmt.Errorf("%w: fusion pattern %s decomposition needs at least two ops", errs.ErrInvalidArgument, p.ID)
	}
	seen := make(map[OpType]bool, len(p.DecomposesTo))
	for _, op := range p.DecomposesTo {
		if op == p.FusedOp {
			return fmt.Errorf("%w: fusion pattern %s decomposition is circular (contains its fused op)", errs.ErrInvalidArgument, p.ID)
		}
		if _, ok := LookupOpSchema(op); !ok {
			return fmt.Errorf("%w: fusion pattern %s decomposition op %q is not registered", errs.ErrInvalidArgument, p.ID, string(op))
		}
		if seen[op] {
			continue
		}
		seen[op] = true
	}
	return nil
}

func cloneFusionPattern(p FusionPattern) FusionPattern {
	out := p
	out.DecomposesTo = append([]OpType(nil), p.DecomposesTo...)
	return out
}

type fusionPairKey struct {
	first  OpType
	second OpType
}

// FusionPatternRegistry menyimpan pola fusion terdaftar. Pendaftaran
// menolak ID dan pasangan terurut yang duplikat sehingga lookup
// deterministik. Zero value siap dipakai.
type FusionPatternRegistry struct {
	mu     sync.RWMutex
	order  []string
	byID   map[string]FusionPattern
	byPair map[fusionPairKey]string
}

// NewFusionPatternRegistry membuat registry kosong.
func NewFusionPatternRegistry() *FusionPatternRegistry {
	return &FusionPatternRegistry{
		byID:   make(map[string]FusionPattern),
		byPair: make(map[fusionPairKey]string),
	}
}

// Register menambahkan satu pola fusion setelah validasi metadata. Pola
// yang melintasi boundary reduksi/transpose/sinkronisasi/efek (op yang
// IsFusionBoundary) ditolak pada level registry: boundary dipertahankan
// secara default-deny sampai implementasi terspesialisasi yang legal ada.
func (r *FusionPatternRegistry) Register(pattern FusionPattern) error {
	if r == nil {
		return fmt.Errorf("%w: nil fusion pattern registry", errs.ErrInvalidArgument)
	}
	if err := pattern.Validate(); err != nil {
		return err
	}
	if IsFusionBoundary(pattern.First) || IsFusionBoundary(pattern.Second) {
		return fmt.Errorf("%w: fusion pattern %s crosses a fusion boundary (%s + %s)", errs.ErrInvalidArgument, pattern.ID, pattern.First, pattern.Second)
	}
	if pattern.Priority == 0 {
		pattern.Priority = FusionPriorityUnspecified
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.byID == nil {
		r.byID = make(map[string]FusionPattern)
	}
	if r.byPair == nil {
		r.byPair = make(map[fusionPairKey]string)
	}
	if _, exists := r.byID[pattern.ID]; exists {
		return fmt.Errorf("%w: duplicate fusion pattern %s", errs.ErrInvalidState, pattern.ID)
	}
	key := fusionPairKey{first: pattern.First, second: pattern.Second}
	if other, exists := r.byPair[key]; exists {
		return fmt.Errorf("%w: fusion pattern %s duplicates pair %s + %s already registered as %s", errs.ErrInvalidState, pattern.ID, pattern.First, pattern.Second, other)
	}
	r.byID[pattern.ID] = cloneFusionPattern(pattern)
	r.byPair[key] = pattern.ID
	r.order = append(r.order, pattern.ID)
	return nil
}

// Lookup mengembalikan salinan pola berdasarkan ID.
func (r *FusionPatternRegistry) Lookup(id string) (FusionPattern, bool) {
	if r == nil {
		return FusionPattern{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	pattern, ok := r.byID[id]
	if !ok {
		return FusionPattern{}, false
	}
	return cloneFusionPattern(pattern), true
}

// LookupByPair mengembalikan salinan pola untuk pasangan op terurut.
func (r *FusionPatternRegistry) LookupByPair(first, second OpType) (FusionPattern, bool) {
	if r == nil {
		return FusionPattern{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	id, ok := r.byPair[fusionPairKey{first: first, second: second}]
	if !ok {
		return FusionPattern{}, false
	}
	return cloneFusionPattern(r.byID[id]), true
}

// Patterns mengembalikan semua pola dalam urutan pendaftaran.
func (r *FusionPatternRegistry) Patterns() []FusionPattern {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]FusionPattern, 0, len(r.order))
	for _, id := range r.order {
		out = append(out, cloneFusionPattern(r.byID[id]))
	}
	return out
}

func builtInFusionPatterns() []FusionPattern {
	return []FusionPattern{
		{ID: "fused_add_relu", First: OpAdd, Second: OpRelu, FusedOp: OpType(FusedAddRelu), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpAdd, OpRelu}, Priority: FusionPriorityElementwise},
		{ID: "fused_add_sigmoid", First: OpAdd, Second: OpSigmoid, FusedOp: OpType(FusedAddSigmoid), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpAdd, OpSigmoid}, Priority: FusionPriorityElementwise},
		{ID: "fused_add_add", First: OpAdd, Second: OpAdd, FusedOp: OpType(FusedAddAdd), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpAdd, OpAdd}, Priority: FusionPriorityElementwise},
		{ID: "fused_mul_add", First: OpMul, Second: OpAdd, FusedOp: OpType(FusedMulAdd), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpMul, OpAdd}, Priority: FusionPriorityElementwise},
		{ID: "fused_mul_mul", First: OpMul, Second: OpMul, FusedOp: OpType(FusedMulMul), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpMul, OpMul}, Priority: FusionPriorityElementwise},
		{ID: "fused_matmul_relu", First: OpMatMul, Second: OpRelu, FusedOp: OpType(FusedMatMulRelu), Kind: FusionKindLinear, ShapeRule: FusionShapeMatMulRank2, DecomposesTo: []OpType{OpMatMul, OpRelu}, Priority: FusionPriorityDeferred},
		{ID: "fused_elementwise_chain", First: OpAdd, Second: OpMul, FusedOp: OpType(FusedElementwiseChain), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpAdd, OpMul}, Priority: FusionPriorityElementwise},
		{ID: "fused_sigmoid_mul", First: OpSigmoid, Second: OpMul, FusedOp: OpType(FusedSigmoidMul), Kind: FusionKindElementwise, ShapeRule: FusionShapeElementwise, DecomposesTo: []OpType{OpSigmoid, OpMul}, Priority: FusionPriorityElementwise},
		{ID: "fused_layer_norm_matmul", First: OpLayerNorm, Second: OpMatMul, FusedOp: OpType(FusedLayerNormMatMul), Kind: FusionKindNormalization, ShapeRule: FusionShapeLayerNormMatMul, DecomposesTo: []OpType{OpLayerNorm, OpMatMul}, Priority: FusionPriorityDeferred},
	}
}

// CanFuse reports whether op2 can be fused immediately after op1. Pasangan
// legal didefinisikan oleh pattern registry bawaan (lihat
// DefaultFusionPatterns); fusion tidak pernah melintasi boundary
// (reduksi, transpose, sinkronisasi).
func CanFuse(op1, op2 OpType) bool {
	if IsFusionBoundary(op1) || IsFusionBoundary(op2) {
		return false
	}
	_, ok := LookupFusionPattern(op1, op2)
	return ok
}

var (
	defaultFusionRegistryOnce     sync.Once
	defaultFusionRegistryInstance *FusionPatternRegistry
)

func defaultFusionPatternRegistry() *FusionPatternRegistry {
	defaultFusionRegistryOnce.Do(func() {
		reg := NewFusionPatternRegistry()
		for _, pattern := range builtInFusionPatterns() {
			if err := reg.Register(pattern); err != nil {
				panic(fmt.Sprintf("compiler: register built-in fusion pattern %s: %v", pattern.ID, err))
			}
		}
		defaultFusionRegistryInstance = reg
	})
	return defaultFusionRegistryInstance
}

// DefaultFusionPatterns mengembalikan pola fusion bawaan dalam urutan
// pendaftaran. Slice yang dikembalikan adalah salinan.
func DefaultFusionPatterns() []FusionPattern {
	return defaultFusionPatternRegistry().Patterns()
}

// LookupFusionPattern mengembalikan pola bawaan untuk pasangan op terurut.
func LookupFusionPattern(first, second OpType) (FusionPattern, bool) {
	return defaultFusionPatternRegistry().LookupByPair(first, second)
}
