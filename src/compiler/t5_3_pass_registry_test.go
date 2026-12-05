package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func t53Meta(name string, group PassGroup, before, after []string) PassMetadata {
	return PassMetadata{
		Name:           name,
		Version:        1,
		Group:          group,
		Preconditions:  []string{"graph is valid"},
		Postconditions: []string{"graph remains valid"},
		Invariants:     []string{"pass is deterministic"},
		RunsBefore:     before,
		RunsAfter:      after,
	}
}

type recordingPass struct {
	name string
	runs *int
}

func (p recordingPass) Name() string { return p.name }

func (p recordingPass) Run(g *Graph) (PassDiagnostic, error) {
	if p.runs != nil {
		*p.runs++
	}
	return PassDiagnostic{
		Pass:        p.name,
		Applied:     true,
		NodesBefore: len(g.Nodes()),
		NodesAfter:  len(g.Nodes()),
		Reason:      "recorded",
	}, nil
}

func countNodesByOp(g *Graph, op OpType) int {
	count := 0
	for _, n := range g.Nodes() {
		if n.Op == op {
			count++
		}
	}
	return count
}

func TestPassMetadataCompleteForBuiltIns(t *testing.T) {
	metas := RegisteredPasses()
	if len(metas) != len(DefaultPassOrder) {
		t.Fatalf("RegisteredPasses = %d passes, want %d", len(metas), len(DefaultPassOrder))
	}
	for _, meta := range metas {
		if err := meta.Validate(); err != nil {
			t.Fatalf("pass %s metadata invalid: %v", meta.Name, err)
		}
		if meta.Version < 1 || !meta.Group.Valid() {
			t.Fatalf("pass %s has incomplete metadata: %+v", meta.Name, meta)
		}
	}
}

func TestRegisteredPassesPreserveDefaultOrder(t *testing.T) {
	metas := RegisteredPasses()
	if len(metas) != len(DefaultPassOrder) {
		t.Fatalf("registered passes = %d, want %d", len(metas), len(DefaultPassOrder))
	}
	for i, want := range DefaultPassOrder {
		if metas[i].Name != want {
			t.Fatalf("resolved pass order[%d] = %s, want %s", i, metas[i].Name, want)
		}
	}
}

func TestLookupPassMetadataDefensiveCopy(t *testing.T) {
	meta, ok := LookupPassMetadata("fusion")
	if !ok {
		t.Fatal("fusion metadata not found")
	}
	if len(meta.RunsAfter) == 0 || len(meta.Preconditions) == 0 {
		t.Fatalf("fusion metadata incomplete: %+v", meta)
	}
	meta.RunsAfter[0] = "hacked"
	meta.Preconditions[0] = "hacked"
	again, ok := LookupPassMetadata("fusion")
	if !ok {
		t.Fatal("fusion metadata missing on second lookup")
	}
	if again.RunsAfter[0] == "hacked" || again.Preconditions[0] == "hacked" {
		t.Fatal("LookupPassMetadata returned shared slices")
	}
}

func TestPassRegistryResolveRespectsConstraints(t *testing.T) {
	reg := defaultPassRegistry()
	names, err := reg.ResolveNames([]string{"fusion", "constant_fold", "shape_propagation"})
	if err != nil {
		t.Fatalf("ResolveNames: %v", err)
	}
	want := []string{"shape_propagation", "constant_fold", "fusion"}
	if len(names) != len(want) {
		t.Fatalf("resolved = %v, want %v", names, want)
	}
	for i := range want {
		if names[i] != want[i] {
			t.Fatalf("resolved[%d] = %s, want %s (full %v)", i, names[i], want[i], names)
		}
	}
	if _, err := reg.ResolveNames([]string{"fusion", "fusion"}); err == nil {
		t.Fatal("duplicate pass selection should fail")
	}
	if _, err := reg.ResolveNames([]string{"not-a-pass"}); err == nil {
		t.Fatal("unknown pass selection should fail")
	}
}

func TestPassRegistryGroups(t *testing.T) {
	reg := defaultPassRegistry()
	cases := []struct {
		group PassGroup
		want  []string
	}{
		{PassGroupAnalysis, []string{"shape_propagation"}},
		{PassGroupSimplification, []string{"constant_fold", "common_subexpression_elimination", "dead_code_elimination"}},
		{PassGroupLayout, []string{"layout_propagation"}},
		{PassGroupFusion, []string{"fusion"}},
	}
	for _, tc := range cases {
		got := reg.NamesByGroup(tc.group)
		if len(got) != len(tc.want) {
			t.Fatalf("group %s = %v, want %v", tc.group, got, tc.want)
		}
		for i := range tc.want {
			if got[i] != tc.want[i] {
				t.Fatalf("group %s[%d] = %s, want %s", tc.group, i, got[i], tc.want[i])
			}
		}
	}
}

func TestPassRegistryRejectsDuplicateMismatchAndInvalid(t *testing.T) {
	runs := 0
	reg := NewPassRegistry()
	meta := t53Meta("alpha", PassGroupAnalysis, nil, nil)
	if err := reg.Register(meta, recordingPass{name: "alpha", runs: &runs}); err != nil {
		t.Fatalf("Register alpha: %v", err)
	}
	if err := reg.Register(meta, recordingPass{name: "alpha", runs: &runs}); err == nil {
		t.Fatal("duplicate pass registration should fail")
	}
	if err := reg.Register(t53Meta("beta", PassGroupAnalysis, nil, nil), recordingPass{name: "other", runs: &runs}); err == nil {
		t.Fatal("pass/metadata name mismatch should fail")
	}
	if err := reg.Register(t53Meta("gamma", PassGroupAnalysis, nil, nil), nil); err == nil {
		t.Fatal("nil pass registration should fail")
	}

	invalid := []PassMetadata{
		func() PassMetadata { m := t53Meta("v0", PassGroupAnalysis, nil, nil); m.Version = 0; return m }(),
		func() PassMetadata {
			m := t53Meta("nopre", PassGroupAnalysis, nil, nil)
			m.Preconditions = nil
			return m
		}(),
		func() PassMetadata { m := t53Meta("badgroup", PassGroup("bogus"), nil, nil); return m }(),
		t53Meta("selfbefore", PassGroupAnalysis, []string{"selfbefore"}, nil),
		t53Meta("contra", PassGroupAnalysis, []string{"alpha"}, []string{"alpha"}),
	}
	for _, m := range invalid {
		fresh := NewPassRegistry()
		if err := fresh.Register(m, recordingPass{name: m.Name, runs: &runs}); err == nil {
			t.Fatalf("invalid metadata %+v should be rejected", m)
		}
	}
}

func TestPassRegistryResolveRejectsCycle(t *testing.T) {
	runs := 0
	reg := NewPassRegistry()
	if err := reg.Register(t53Meta("aaa", PassGroupAnalysis, []string{"bbb"}, nil), recordingPass{name: "aaa", runs: &runs}); err != nil {
		t.Fatalf("Register aaa: %v", err)
	}
	if err := reg.Register(t53Meta("bbb", PassGroupAnalysis, []string{"aaa"}, nil), recordingPass{name: "bbb", runs: &runs}); err != nil {
		t.Fatalf("Register bbb: %v", err)
	}
	_, err := reg.ResolveNames([]string{"aaa", "bbb"})
	if err == nil {
		t.Fatal("cyclic ordering constraints should fail")
	}
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("cycle error = %v, want ErrInvalidState", err)
	}
}

func TestPassPresetConfig(t *testing.T) {
	for _, preset := range PassPresetNames() {
		cfg, err := PassPresetConfig(preset)
		if err != nil {
			t.Fatalf("PassPresetConfig(%q): %v", preset, err)
		}
		if cfg.Preset != preset {
			t.Fatalf("cfg.Preset = %q, want %q", cfg.Preset, preset)
		}
		if err := cfg.Validate(); err != nil {
			t.Fatalf("preset %q config invalid: %v", preset, err)
		}
	}
	if _, err := PassPresetConfig("bogus"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unknown preset error = %v, want ErrInvalidArgument", err)
	}
}

func buildT53AddReluGraph(t *testing.T) *Graph {
	t.Helper()
	g := NewGraph("t53-add-relu")
	in1, _ := g.AddValue(dtype.Float32, []int64{2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, in1, in2)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g
}

func TestRunPipelineAnalysisOnlyPreset(t *testing.T) {
	g := buildT53AddReluGraph(t)
	cfg := &PassConfig{Preset: PassPresetAnalysisOnly}
	diags, err := RunPipeline(g, cfg)
	if err != nil {
		t.Fatalf("RunPipeline analysis-only: %v", err)
	}
	if len(diags) != 1 || diags[0].Pass != "shape_propagation" {
		t.Fatalf("analysis-only diags = %+v, want only shape_propagation", diags)
	}
}

func TestRunPipelineNoFusionPresetPreservesOtherPasses(t *testing.T) {
	g := buildT53AddReluGraph(t)
	diags, err := RunPipeline(g, &PassConfig{Preset: PassPresetNoFusion})
	if err != nil {
		t.Fatalf("RunPipeline no-fusion: %v", err)
	}
	for _, d := range diags {
		if d.Pass == "fusion" {
			t.Fatal("fusion ran under no-fusion preset")
		}
	}
	if countNodesByOp(g, OpType(FusedAddRelu)) != 0 {
		t.Fatal("no-fusion preset produced a fused node")
	}
	if countNodesByOp(g, OpAdd) != 1 || countNodesByOp(g, OpRelu) != 1 {
		t.Fatal("no-fusion preset changed unfused structure")
	}
}

func TestRunPipelineDefaultStillFuses(t *testing.T) {
	g := buildT53AddReluGraph(t)
	if _, err := RunPipeline(g, nil); err != nil {
		t.Fatalf("RunPipeline default: %v", err)
	}
	if countNodesByOp(g, OpType(FusedAddRelu)) != 1 {
		t.Fatal("default pipeline no longer fuses add+relu")
	}
}

func TestRunPipelineReferencePresetIsNoOp(t *testing.T) {
	g := buildT53AddReluGraph(t)
	before, err := g.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint before: %v", err)
	}
	diags, err := RunPipeline(g, &PassConfig{Preset: PassPresetReference})
	if err != nil {
		t.Fatalf("RunPipeline reference: %v", err)
	}
	if len(diags) != 0 {
		t.Fatalf("reference preset ran passes: %+v", diags)
	}
	after, err := g.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint after: %v", err)
	}
	if before != after {
		t.Fatalf("reference preset mutated graph: %s -> %s", before, after)
	}
}

func TestRunPipelineRejectsUnknownPresetAndDisabled(t *testing.T) {
	g := buildT53AddReluGraph(t)
	if _, err := RunPipeline(g, &PassConfig{Preset: "bogus"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unknown preset error = %v, want ErrInvalidArgument", err)
	}
	if _, err := RunPipeline(g, &PassConfig{Disabled: map[string]bool{"bogus": true}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unknown disabled error = %v, want ErrInvalidArgument", err)
	}
}

func TestRunPipelineCustomRegistry(t *testing.T) {
	runs := 0
	reg := NewPassRegistry()
	if err := reg.Register(t53Meta("recording", PassGroupAnalysis, nil, nil), recordingPass{name: "recording", runs: &runs}); err != nil {
		t.Fatalf("Register recording: %v", err)
	}
	g := buildT53AddReluGraph(t)
	diags, err := RunPipeline(g, &PassConfig{Registry: reg})
	if err != nil {
		t.Fatalf("RunPipeline custom registry: %v", err)
	}
	if runs != 1 {
		t.Fatalf("custom pass ran %d times, want 1", runs)
	}
	if len(diags) != 1 || diags[0].Pass != "recording" {
		t.Fatalf("custom diags = %+v, want recording only", diags)
	}
}
