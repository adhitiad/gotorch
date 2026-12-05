package compiler

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

type builtInPassSpec struct {
	meta PassMetadata
	pass Pass
}

// builtInPassSpecs adalah satu-satunya daftar pass bawaan. Urutan slice ini
// adalah urutan pendaftaran dan sekaligus tie-breaker resolusi topologis.
func builtInPassSpecs() []builtInPassSpec {
	return []builtInPassSpec{
		{
			meta: PassMetadata{
				Name:                "shape_propagation",
				Version:             1,
				Group:               PassGroupAnalysis,
				Preconditions:       []string{"graph is structurally valid"},
				Postconditions:      []string{"known operator outputs have dtype and shape"},
				Invariants:          []string{"graph structure is unchanged", "metadata commit is atomic on failure"},
				RequiredAnalyses:    []AnalysisID{AnalysisOperatorSchema},
				InvalidatedAnalyses: []AnalysisID{AnalysisShapeDtype},
				RunsBefore:          []string{"constant_fold", "common_subexpression_elimination", "dead_code_elimination", "layout_propagation", "fusion"},
			},
			pass: passFunc{name: "shape_propagation", fn: RunShapePropagation},
		},
		{
			meta: PassMetadata{
				Name:                "constant_fold",
				Version:             1,
				Group:               PassGroupSimplification,
				Preconditions:       []string{"graph passes ValidateWithArity", "foldable inputs have constant values", "input shapes are known"},
				Postconditions:      []string{"foldable constant operations are replaced by constant nodes", "graph remains valid"},
				Invariants:          []string{"side-effect nodes and output markers are never folded", "arithmetic uses float64 IEEE 754 semantics"},
				RequiredAnalyses:    []AnalysisID{AnalysisShapeDtype, AnalysisConstantValues},
				InvalidatedAnalyses: []AnalysisID{AnalysisShapeDtype, AnalysisConstantValues, AnalysisLiveness, AnalysisLayoutOrder, AnalysisFusionLegality},
				RunsAfter:           []string{"shape_propagation"},
				RunsBefore:          []string{"common_subexpression_elimination", "dead_code_elimination", "fusion"},
			},
			pass: passFunc{name: "constant_fold", fn: RunConstantFold},
		},
		{
			meta: PassMetadata{
				Name:                "common_subexpression_elimination",
				Version:             1,
				Group:               PassGroupSimplification,
				Preconditions:       []string{"output dtypes and shapes are known"},
				Postconditions:      []string{"no two live pure deterministic nodes compute the same expression"},
				Invariants:          []string{"side-effect nodes are never eliminated", "graph validity is preserved"},
				RequiredAnalyses:    []AnalysisID{AnalysisShapeDtype},
				InvalidatedAnalyses: []AnalysisID{AnalysisLiveness, AnalysisLayoutOrder, AnalysisFusionLegality},
				RunsAfter:           []string{"shape_propagation", "constant_fold"},
				RunsBefore:          []string{"dead_code_elimination", "fusion"},
			},
			pass: passFunc{name: "common_subexpression_elimination", fn: RunCommonSubexpressionElimination},
		},
		{
			meta: PassMetadata{
				Name:                "dead_code_elimination",
				Version:             1,
				Group:               PassGroupSimplification,
				Preconditions:       []string{"graph is structurally valid"},
				Postconditions:      []string{"only live nodes remain"},
				Invariants:          []string{"output and side-effect nodes are live roots"},
				RequiredAnalyses:    []AnalysisID{AnalysisLiveness},
				InvalidatedAnalyses: []AnalysisID{AnalysisLiveness, AnalysisLayoutOrder, AnalysisFusionLegality},
				RunsAfter:           []string{"shape_propagation", "constant_fold", "common_subexpression_elimination"},
				RunsBefore:          []string{"layout_propagation", "fusion"},
			},
			pass: passFunc{name: "dead_code_elimination", fn: RunEliminateDeadCode},
		},
		{
			meta: PassMetadata{
				Name:                "layout_propagation",
				Version:             1,
				Group:               PassGroupLayout,
				Preconditions:       []string{"graph passes ValidateWithArity", "contiguous layout contract applies"},
				Postconditions:      []string{"node order remains topological", "resulting graph remains valid"},
				Invariants:          []string{"node, value, and edge sets are unchanged"},
				RequiredAnalyses:    []AnalysisID{AnalysisLayoutOrder},
				InvalidatedAnalyses: []AnalysisID{AnalysisLayoutOrder, AnalysisLiveness, AnalysisFusionLegality},
				RunsAfter:           []string{"shape_propagation", "dead_code_elimination"},
				RunsBefore:          []string{"fusion"},
			},
			pass: passFunc{name: "layout_propagation", fn: RunLayoutPropagation},
		},
		{
			meta: PassMetadata{
				Name:                "fusion",
				Version:             1,
				Group:               PassGroupFusion,
				Preconditions:       []string{"graph passes ValidateWithArity", "fused operators are registered"},
				Postconditions:      []string{"legal adjacent pairs are fused", "graph remains valid"},
				Invariants:          []string{"side-effect nodes are never fused", "fusion legality rules are enforced"},
				RequiredAnalyses:    []AnalysisID{AnalysisShapeDtype, AnalysisFusionLegality},
				InvalidatedAnalyses: []AnalysisID{AnalysisFusionLegality, AnalysisLiveness, AnalysisLayoutOrder},
				RunsAfter:           []string{"shape_propagation", "constant_fold", "common_subexpression_elimination", "dead_code_elimination", "layout_propagation"},
			},
			pass: passFunc{name: "fusion", fn: RunFusion},
		},
	}
}

var (
	defaultPassRegistryOnce     sync.Once
	defaultPassRegistryInstance *PassRegistry
)

// defaultPassRegistry mengembalikan registry bawaan singleton yang read-only
// setelah dibangun. Pendaftaran pass kustom memakai registry instance sendiri.
func defaultPassRegistry() *PassRegistry {
	defaultPassRegistryOnce.Do(func() {
		reg := NewPassRegistry()
		for _, spec := range builtInPassSpecs() {
			if err := reg.Register(spec.meta, spec.pass); err != nil {
				panic(fmt.Sprintf("compiler: register built-in pass %s: %v", spec.meta.Name, err))
			}
		}
		defaultPassRegistryInstance = reg
	})
	return defaultPassRegistryInstance
}

// RegisteredPasses mengembalikan metadata pass bawaan dalam urutan pipeline
// hasil resolusi batasan urutan. Slice yang dikembalikan adalah salinan.
func RegisteredPasses() []PassMetadata {
	reg := defaultPassRegistry()
	metas, err := reg.ResolveMetadata(reg.Names())
	if err != nil {
		return nil
	}
	return metas
}

// LookupPassMetadata mengembalikan metadata pass bawaan berdasarkan nama.
func LookupPassMetadata(name string) (PassMetadata, bool) {
	return defaultPassRegistry().Lookup(name)
}

// PassPresetNames mengembalikan nama preset pipeline yang dikenal.
func PassPresetNames() []string {
	return []string{PassPresetDefault, PassPresetAnalysisOnly, PassPresetNoFusion, PassPresetReference}
}

func validPassPreset(preset string) bool {
	switch preset {
	case "", PassPresetDefault, PassPresetAnalysisOnly, PassPresetNoFusion, PassPresetReference:
		return true
	default:
		return false
	}
}

// PassPresetConfig membuat PassConfig untuk satu preset debug.
func PassPresetConfig(preset string) (PassConfig, error) {
	if !validPassPreset(preset) {
		return PassConfig{}, fmt.Errorf("%w: unknown pass preset %q", errs.ErrInvalidArgument, preset)
	}
	if preset == "" {
		preset = PassPresetDefault
	}
	return PassConfig{Preset: preset}, nil
}

// Validate memeriksa preset dan nama pass Disabled terhadap registry yang
// akan dipakai. Config nil dianggap valid dan berarti preset default.
func (c *PassConfig) Validate() error {
	_, err := selectedPassNames(passRegistryForConfig(c), c)
	return err
}

func passRegistryForConfig(cfg *PassConfig) *PassRegistry {
	if cfg != nil && cfg.Registry != nil {
		return cfg.Registry
	}
	return defaultPassRegistry()
}

// selectedPassNames memilih pass untuk satu config dalam urutan pendaftaran.
// Resolusi topologi oleh registry kemudian memastikan batasan urutan.
func selectedPassNames(reg *PassRegistry, cfg *PassConfig) ([]string, error) {
	if reg == nil {
		return nil, fmt.Errorf("%w: nil pass registry", errs.ErrInvalidArgument)
	}
	preset := PassPresetDefault
	var disabled map[string]bool
	if cfg != nil {
		if cfg.Preset != "" {
			preset = cfg.Preset
		}
		disabled = cfg.Disabled
	}
	if !validPassPreset(preset) {
		return nil, fmt.Errorf("%w: unknown pass preset %q", errs.ErrInvalidArgument, preset)
	}
	for name := range disabled {
		if _, ok := reg.Lookup(name); !ok {
			return nil, fmt.Errorf("%w: unknown pass %q in Disabled", errs.ErrInvalidArgument, name)
		}
	}
	var names []string
	switch preset {
	case PassPresetDefault:
		names = reg.Names()
	case PassPresetAnalysisOnly:
		names = reg.NamesByGroup(PassGroupAnalysis)
	case PassPresetNoFusion:
		for _, name := range reg.Names() {
			meta, _ := reg.Lookup(name)
			if meta.Group != PassGroupFusion {
				names = append(names, name)
			}
		}
	case PassPresetReference:
		names = nil
	}
	if len(disabled) == 0 {
		return names, nil
	}
	filtered := make([]string, 0, len(names))
	for _, name := range names {
		if !disabled[name] {
			filtered = append(filtered, name)
		}
	}
	return filtered, nil
}
