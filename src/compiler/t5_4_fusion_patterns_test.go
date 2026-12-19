package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func fusionCheckByName(t *testing.T, report FusionLegalityReport, name string) FusionCheck {
	t.Helper()
	for _, check := range report.Checks {
		if check.Name == name {
			return check
		}
	}
	t.Fatalf("check %q missing from report %+v", name, report)
	return FusionCheck{}
}

func buildT54AddRelu(t *testing.T) (*Graph, *Node, *Node) {
	t.Helper()
	g := NewGraph("t54-add-relu")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g, add, relu
}

func TestDefaultFusionPatternsPreserved(t *testing.T) {
	patterns := DefaultFusionPatterns()
	if len(patterns) != 9 {
		t.Fatalf("default patterns = %d, want 9", len(patterns))
	}
	cases := []struct {
		first, second OpType
		want          string
	}{
		{OpAdd, OpRelu, string(FusedAddRelu)},
		{OpAdd, OpSigmoid, string(FusedAddSigmoid)},
		{OpAdd, OpAdd, string(FusedAddAdd)},
		{OpAdd, OpMul, string(FusedElementwiseChain)},
		{OpMul, OpAdd, string(FusedMulAdd)},
		{OpMul, OpMul, string(FusedMulMul)},
		{OpSigmoid, OpMul, string(FusedSigmoidMul)},
		{OpMatMul, OpRelu, string(FusedMatMulRelu)},
		{OpLayerNorm, OpMatMul, string(FusedLayerNormMatMul)},
	}
	for _, tc := range cases {
		pattern, ok := LookupFusionPattern(tc.first, tc.second)
		if !ok {
			t.Fatalf("pattern %s + %s missing", tc.first, tc.second)
		}
		if string(pattern.FusedOp) != tc.want {
			t.Fatalf("pattern %s + %s fused op = %s, want %s", tc.first, tc.second, pattern.FusedOp, tc.want)
		}
		if got := fusedOpType(tc.first, tc.second); got != tc.want {
			t.Fatalf("fusedOpType %s + %s = %s, want %s", tc.first, tc.second, got, tc.want)
		}
	}
	// Salinan defensif: mutasi hasil Patterns tidak boleh merusak registry.
	patterns[0].DecomposesTo[0] = OpRelu
	again, ok := LookupFusionPattern(OpAdd, OpRelu)
	if !ok || again.DecomposesTo[0] != OpAdd {
		t.Fatal("Patterns returned shared decomposition slices")
	}
}

func TestFusionPatternRegistryValidation(t *testing.T) {
	valid := FusionPattern{
		ID:           "test_mul_relu",
		First:        OpMul,
		Second:       OpRelu,
		FusedOp:      OpType(FusedAddRelu),
		Kind:         FusionKindActivation,
		ShapeRule:    FusionShapeElementwise,
		DecomposesTo: []OpType{OpMul, OpRelu},
	}
	reg := NewFusionPatternRegistry()
	if err := reg.Register(valid); err != nil {
		t.Fatalf("Register valid pattern: %v", err)
	}
	if err := reg.Register(valid); err == nil {
		t.Fatal("duplicate pattern ID should fail")
	}
	duplicatePair := valid
	duplicatePair.ID = "test_mul_relu_other"
	if err := reg.Register(duplicatePair); err == nil {
		t.Fatal("duplicate pair should fail")
	}

	invalid := []FusionPattern{
		func() FusionPattern { p := valid; p.ID = "bad id"; return p }(),
		func() FusionPattern { p := valid; p.First = OpType("nope"); return p }(),
		func() FusionPattern { p := valid; p.FusedOp = OpType("nope_fused"); return p }(),
		func() FusionPattern { p := valid; p.Kind = FusionKindUnknown; return p }(),
		func() FusionPattern { p := valid; p.ShapeRule = FusionShapeRule("bogus"); return p }(),
		func() FusionPattern { p := valid; p.DecomposesTo = []OpType{OpMul}; return p }(),
		func() FusionPattern { p := valid; p.DecomposesTo = []OpType{OpMul, OpType(FusedAddRelu)}; return p }(),
		func() FusionPattern { p := valid; p.DecomposesTo = []OpType{OpMul, OpType("nope")}; return p }(),
	}
	for i, p := range invalid {
		fresh := NewFusionPatternRegistry()
		if err := fresh.Register(p); err == nil {
			t.Fatalf("invalid pattern case %d (%+v) should be rejected", i, p)
		}
	}
}

func TestCheckFusionLegalityReportsAllChecks(t *testing.T) {
	g, add, relu := buildT54AddRelu(t)
	report := CheckFusionLegality(g, add, relu)
	if !report.Legal {
		t.Fatalf("legal pair reported illegal: %+v", report.FailedReasons())
	}
	if report.PatternID != "fused_add_relu" {
		t.Fatalf("pattern ID = %q, want fused_add_relu", report.PatternID)
	}
	want := []string{"structure", "pattern", "fan_out", "side_effects", "mutation", "aliasing", "dtype", "shape", "layout", "synchronization", "backend_capability"}
	if len(report.Checks) != len(want) {
		t.Fatalf("checks = %d, want %d: %+v", len(report.Checks), len(want), report.Checks)
	}
	for _, name := range want {
		check := fusionCheckByName(t, report, name)
		if !check.Passed {
			t.Fatalf("check %s failed on legal pair: %s", name, check.Reason)
		}
	}
}

func TestFusionLegalityRejectsFanOutAliasMutationSideEffect(t *testing.T) {
	t.Run("fan_out", func(t *testing.T) {
		g, add, relu := buildT54AddRelu(t)
		if _, err := g.AddNode(OpRelu, add.Outputs[0]); err != nil {
			t.Fatalf("AddNode extra consumer: %v", err)
		}
		report := CheckFusionLegality(g, add, relu)
		if report.Legal {
			t.Fatal("fan-out pair reported legal")
		}
		if fusionCheckByName(t, report, "fan_out").Passed {
			t.Fatal("fan_out check should fail")
		}
	})
	t.Run("aliasing", func(t *testing.T) {
		g, add, relu := buildT54AddRelu(t)
		if err := g.SetAliasConstraint(add.Outputs[0].ID, true); err != nil {
			t.Fatalf("SetAliasConstraint: %v", err)
		}
		report := CheckFusionLegality(g, add, relu)
		if report.Legal || fusionCheckByName(t, report, "aliasing").Passed {
			t.Fatalf("alias-constrained internal value should be illegal: %+v", report)
		}
	})
	t.Run("mutation", func(t *testing.T) {
		g, add, relu := buildT54AddRelu(t)
		if err := g.MarkMutableState(add.Outputs[0].ID, true); err != nil {
			t.Fatalf("MarkMutableState: %v", err)
		}
		report := CheckFusionLegality(g, add, relu)
		if report.Legal || fusionCheckByName(t, report, "mutation").Passed {
			t.Fatalf("mutable internal value should be illegal: %+v", report)
		}
	})
	t.Run("side_effects", func(t *testing.T) {
		g, add, relu := buildT54AddRelu(t)
		relu.Attrs[AttrSideEffect] = true
		report := CheckFusionLegality(g, add, relu)
		if report.Legal || fusionCheckByName(t, report, "side_effects").Passed {
			t.Fatalf("side-effect pair should be illegal: %+v", report)
		}
	})
}

func TestFusionLegalityRejectsShapeMismatch(t *testing.T) {
	g := NewGraph("t54-shape-mismatch")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{3})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	add.Outputs[0].DType = dtype.Float32
	add.Outputs[0].Shape = []int64{2}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	relu.Outputs[0].DType = dtype.Float32
	relu.Outputs[0].Shape = []int64{2}

	report := CheckFusionLegality(g, add, relu)
	if report.Legal || fusionCheckByName(t, report, "shape").Passed {
		t.Fatalf("shape-mismatched pair should be illegal: %+v", report)
	}
}

func TestFusionLegalityCustomRegistryPattern(t *testing.T) {
	g := NewGraph("t54-custom-pattern")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	mul, err := g.AddNode(OpMul, a, b)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	relu, err := g.AddNode(OpRelu, mul.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	if report := CheckFusionLegality(g, mul, relu); report.Legal {
		t.Fatal("mul + relu should be illegal under the default registry")
	}
	reg := NewFusionPatternRegistry()
	pattern := FusionPattern{
		ID:           "test_mul_relu",
		First:        OpMul,
		Second:       OpRelu,
		FusedOp:      OpType(FusedAddRelu),
		Kind:         FusionKindActivation,
		ShapeRule:    FusionShapeElementwise,
		DecomposesTo: []OpType{OpMul, OpRelu},
	}
	if err := reg.Register(pattern); err != nil {
		t.Fatalf("Register custom pattern: %v", err)
	}
	report := CheckFusionLegalityWithRegistry(g, mul, relu, reg)
	if !report.Legal {
		t.Fatalf("custom pattern pair should be legal: %+v", report.FailedReasons())
	}
	group, err := DescribeFusionGroupWithRegistry(g, mul, relu, reg)
	if err != nil {
		t.Fatalf("DescribeFusionGroupWithRegistry: %v", err)
	}
	if group.PatternID != "test_mul_relu" {
		t.Fatalf("group pattern = %q, want test_mul_relu", group.PatternID)
	}
	if _, err := DescribeFusionGroup(g, mul, relu); err == nil {
		t.Fatal("default DescribeFusionGroup should reject unregistered pair")
	}
}

func TestDescribeFusionGroup(t *testing.T) {
	g := buildT53AddReluGraph(t)
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	var addNode, reluNode, outNode *Node
	for _, n := range g.Nodes() {
		switch n.Op {
		case OpAdd:
			addNode = n
		case OpRelu:
			reluNode = n
		case OpOutput:
			outNode = n
		}
	}
	if addNode == nil || reluNode == nil || outNode == nil {
		t.Fatal("fixture graph incomplete")
	}
	group, err := DescribeFusionGroup(g, addNode, reluNode)
	if err != nil {
		t.Fatalf("DescribeFusionGroup: %v", err)
	}
	if group.PatternID != "fused_add_relu" || group.FusedOp != OpType(FusedAddRelu) {
		t.Fatalf("group pattern = %q/%s, want fused_add_relu", group.PatternID, group.FusedOp)
	}
	if len(group.Nodes) != 2 || group.Nodes[0] != addNode.ID || group.Nodes[1] != reluNode.ID {
		t.Fatalf("group nodes = %v, want [%d %d]", group.Nodes, addNode.ID, reluNode.ID)
	}
	if len(group.InternalValues) != 1 || group.InternalValues[0] != addNode.Outputs[0].ID {
		t.Fatalf("internal values = %v, want [%d]", group.InternalValues, addNode.Outputs[0].ID)
	}
	if len(group.Inputs) != 2 {
		t.Fatalf("group inputs = %v, want 2 external inputs", group.Inputs)
	}
	if len(group.Outputs) != 1 || group.Outputs[0] != reluNode.Outputs[0].ID {
		t.Fatalf("group outputs = %v, want [%d]", group.Outputs, reluNode.Outputs[0].ID)
	}
	if len(group.Dependencies) != 0 {
		t.Fatalf("dependencies = %v, want none for placeholder inputs", group.Dependencies)
	}
	if len(group.Consumers) != 1 || group.Consumers[0] != outNode.ID {
		t.Fatalf("consumers = %v, want [%d]", group.Consumers, outNode.ID)
	}
	if group.DType != dtype.Float32 || group.Layout != tensor.LayoutContiguous {
		t.Fatalf("group dtype/layout = %v/%v, want float32/contiguous", group.DType, group.Layout)
	}
	if group.Device.ID != "cpu:0" {
		t.Fatalf("group device = %v, want cpu:0", group.Device)
	}
	if group.SideEffects {
		t.Fatal("legal group must not report side effects")
	}
	if _, err := DescribeFusionGroup(g, reluNode, addNode); err == nil {
		t.Fatal("reversed illegal pair should not describe a group")
	}
}

func TestFusionGroupsEnumeratesLegalPairs(t *testing.T) {
	g := buildT53TwoPairGraph(t)
	groups := FusionGroups(g)
	if len(groups) != 2 {
		t.Fatalf("groups = %d, want 2", len(groups))
	}
	for _, group := range groups {
		if group.PatternID != "fused_add_relu" {
			t.Fatalf("group pattern = %q, want fused_add_relu", group.PatternID)
		}
	}
}
