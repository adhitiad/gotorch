package compiler_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/platform"
)

// Regression sesi bug-hunt 2026-12-12 (C14): Place yang gagal di node
// kedua tidak boleh meninggalkan Device node pertama ter-mutasi.
func TestPlaceFailureDoesNotMutateGraph(t *testing.T) {
	g := compiler.NewGraph("test")
	left, _ := g.AddValue(dtype.Float32, []int64{2})
	right, _ := g.AddValue(dtype.Float32, []int64{2})
	addNode, err := g.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	addNode.Outputs[0].DType = dtype.Float32
	reluNode, err := g.AddNode(compiler.OpRelu, addNode.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	reluNode.Outputs[0].DType = dtype.Float32
	if _, err := g.AddNode(compiler.OpOutput, reluNode.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	before := addNode.Outputs[0].Device

	coverage := accelerator.NewCoverageMatrix()
	if err := coverage.Declare(accelerator.CoverageEntry{
		Operator:  "add",
		DType:     dtype.Float32,
		Status:    accelerator.CoverageExperimental,
		Tolerance: accelerator.Tolerance{Absolute: 1e-5, Relative: 1e-5},
	}); err != nil {
		t.Fatalf("Declare: %v", err)
	}
	reg := accelerator.AdapterRegistration{
		Name:     "test-tpu",
		BuildTag: accelerator.AdapterBuildTag("gotorch_tpu"),
		Kind:     accelerator.AdapterKindTPU,
		Targets:  []platform.Target{{OS: "linux", Arch: "amd64"}},
		Coverage: coverage,
	}
	policy := compiler.DefaultPlacementPolicy()
	policy.Fallback = compiler.PlacementFallbackNever
	if _, err := compiler.Place(g, []accelerator.AdapterRegistration{reg}, map[string][]accelerator.Device{
		"test-tpu": {{Kind: accelerator.DeviceKindTPU, ID: "tpu:0"}},
	}, &policy); err == nil {
		t.Fatal("Place harus gagal pada relu tanpa coverage")
	}
	if dev := addNode.Outputs[0].Device; dev != before {
		t.Fatalf("graph pemanggil ter-mutasi parsial pada Place gagal: device=%+v, want %+v", dev, before)
	}
}
