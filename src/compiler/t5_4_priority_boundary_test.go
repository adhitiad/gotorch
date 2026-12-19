package compiler

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func buildT54PriorityGraph(t *testing.T) *Graph {
	t.Helper()
	g := NewGraph("t54-priority")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	mm, err := g.AddNode(OpMatMul, a, b)
	if err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	mmRelu, err := g.AddNode(OpRelu, mm.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode matmul relu: %v", err)
	}
	c, _ := g.AddValue(dtype.Float32, []int64{2})
	d, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, c, d)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	addRelu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode add relu: %v", err)
	}
	_ = addRelu
	if _, err := g.AddNode(OpOutput, mmRelu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

func TestFusionPatternPriorities(t *testing.T) {
	for _, pattern := range DefaultFusionPatterns() {
		want := FusionPriorityElementwise
		if pattern.ID == "fused_matmul_relu" || pattern.ID == "fused_layer_norm_matmul" {
			want = FusionPriorityDeferred
		}
		if pattern.Priority != want {
			t.Fatalf("pattern %s priority = %d, want %d", pattern.ID, pattern.Priority, want)
		}
	}
	chain, ok := LookupFusionPattern(OpAdd, OpMul)
	if !ok || chain.Priority != FusionPriorityElementwise {
		t.Fatalf("elementwise chain pattern = %+v ok=%v, want priority %d", chain, ok, FusionPriorityElementwise)
	}

	reg := NewFusionPatternRegistry()
	pattern := FusionPattern{
		ID:           "test_unprioritized",
		First:        OpMul,
		Second:       OpRelu,
		FusedOp:      OpType(FusedAddRelu),
		Kind:         FusionKindActivation,
		ShapeRule:    FusionShapeElementwise,
		DecomposesTo: []OpType{OpMul, OpRelu},
	}
	if err := reg.Register(pattern); err != nil {
		t.Fatalf("Register unprioritized pattern: %v", err)
	}
	stored, ok := reg.LookupByPair(OpMul, OpRelu)
	if !ok || stored.Priority != FusionPriorityUnspecified {
		t.Fatalf("normalized priority = %+v ok=%v, want %d", stored, ok, FusionPriorityUnspecified)
	}
}

func TestFusionPrioritySelectsElementwiseBeforeMatMul(t *testing.T) {
	g := buildT54PriorityGraph(t)
	fused, err := fuseGraphWithLimit(g, 1)
	if !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("fuseGraphWithLimit error = %v, want ErrInvalidState", err)
	}
	if fused != 1 {
		t.Fatalf("fused before bound = %d, want 1", fused)
	}
	if got := countNodesByOp(g, OpType(FusedAddRelu)); got != 1 {
		t.Fatalf("elementwise fusion count = %d, want 1 (priority winner)", got)
	}
	if got := countNodesByOp(g, OpType(FusedMatMulRelu)); got != 0 {
		t.Fatalf("matmul fusion count = %d, want 0 before bound", got)
	}

	g2 := buildT54PriorityGraph(t)
	fused, err = FuseGraph(g2)
	if err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	if fused != 2 {
		t.Fatalf("fused total = %d, want 2", fused)
	}
	if countNodesByOp(g2, OpType(FusedAddRelu)) != 1 || countNodesByOp(g2, OpType(FusedMatMulRelu)) != 1 {
		t.Fatal("default fusion should eventually fuse both pairs")
	}
}

func TestFusionGroupsOrderedByPriority(t *testing.T) {
	groups := FusionGroups(buildT54PriorityGraph(t))
	if len(groups) != 2 {
		t.Fatalf("groups = %d, want 2", len(groups))
	}
	if groups[0].PatternID != "fused_add_relu" || groups[1].PatternID != "fused_matmul_relu" {
		t.Fatalf("group order = [%s %s], want elementwise before matmul", groups[0].PatternID, groups[1].PatternID)
	}
}

func TestFusionBoundaryKinds(t *testing.T) {
	reductions := []OpType{OpType("sum"), OpType("mean"), OpType("sum_axes"), OpType("mean_axes")}
	for _, op := range reductions {
		if got := FusionKindOf(op); got != FusionKindReduction {
			t.Fatalf("FusionKindOf(%s) = %v, want reduction", op, got)
		}
	}
	transposes := []OpType{OpType("transpose"), OpType("reshape")}
	for _, op := range transposes {
		if got := FusionKindOf(op); got != FusionKindTranspose {
			t.Fatalf("FusionKindOf(%s) = %v, want transpose", op, got)
		}
	}
	boundaries := append(append([]OpType{}, reductions...), transposes...)
	boundaries = append(boundaries, OpOutput, OpPlaceholder, OpConstant, OpType("unknown_op"))
	for _, op := range boundaries {
		if !IsFusionBoundary(op) {
			t.Fatalf("IsFusionBoundary(%s) = false, want true", op)
		}
	}
	for _, op := range []OpType{OpAdd, OpMul, OpRelu, OpMatMul} {
		if IsFusionBoundary(op) {
			t.Fatalf("IsFusionBoundary(%s) = true, want false", op)
		}
	}
}

func TestFusionPatternRegistryRejectsBoundaryPattern(t *testing.T) {
	reg := NewFusionPatternRegistry()
	pattern := FusionPattern{
		ID:           "test_boundary",
		First:        OpAdd,
		Second:       OpOutput,
		FusedOp:      OpType(FusedAddRelu),
		Kind:         FusionKindActivation,
		ShapeRule:    FusionShapeElementwise,
		DecomposesTo: []OpType{OpAdd, OpRelu},
		Priority:     FusionPriorityElementwise,
	}
	err := reg.Register(pattern)
	if err == nil {
		t.Fatal("boundary-crossing pattern registration should fail")
	}
	if !strings.Contains(err.Error(), "boundary") {
		t.Fatalf("error = %v, want boundary mention", err)
	}
}

func TestFusionLegalitySyncKindBlocksCustomPattern(t *testing.T) {
	g := NewGraph("t54-sync-kind")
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

	reg := NewFusionPatternRegistry()
	pattern := FusionPattern{
		ID:           "test_sync_kind",
		First:        OpMul,
		Second:       OpRelu,
		FusedOp:      OpType(FusedAddRelu),
		Kind:         FusionKindSync,
		ShapeRule:    FusionShapeElementwise,
		DecomposesTo: []OpType{OpMul, OpRelu},
		Priority:     FusionPriorityElementwise,
	}
	if err := reg.Register(pattern); err != nil {
		t.Fatalf("Register sync-kind pattern: %v", err)
	}
	report := CheckFusionLegalityWithRegistry(g, mul, relu, reg)
	if report.Legal {
		t.Fatal("sync-kind pattern pair should be illegal")
	}
	if fusionCheckByName(t, report, "synchronization").Passed {
		t.Fatal("synchronization check should fail for sync-kind pattern")
	}
}
