package inference

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

func planIdentity() ModelIdentity {
	return ModelIdentity{ModelID: "tiny-llm", Version: "v1", Revision: "r1"}
}

func TestResolveServingPlanPolicyAndFingerprint(t *testing.T) {
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	req := ServingPlanRequest{
		Identity:     planIdentity(),
		Shapes:       [][]int64{{1, 8}, {8, 8}},
		Operations:   []string{"matmul", " add ", "MATMUL"},
		WeightFormat: "INT8",
		Policy:       BackendPolicy{Preferred: compute.BackendReference},
		Candidates:   []compute.Backend{ref},
	}
	plan, err := ResolveServingPlan(req)
	if err != nil {
		t.Fatal(err)
	}
	if plan.WeightFormat != "int8" {
		t.Fatalf("weight format = %q, want int8", plan.WeightFormat)
	}
	if len(plan.Operations) != 2 || plan.Operations[0] != "add" || plan.Operations[1] != "matmul" {
		t.Fatalf("operations = %v, want [add matmul]", plan.Operations)
	}
	if plan.Decision.Diagnostics.Class != ExecutionClassCPUReference {
		t.Fatalf("class = %q, want cpu_reference", plan.Decision.Diagnostics.Class)
	}
	if plan.Decision.Diagnostics.HardwareAccelerated {
		t.Fatal("reference backend must not claim hardware acceleration")
	}
	if plan.Fingerprint == "" {
		t.Fatal("fingerprint is empty")
	}
	again, err := ResolveServingPlan(req)
	if err != nil {
		t.Fatal(err)
	}
	if again.Fingerprint != plan.Fingerprint {
		t.Fatalf("fingerprint not deterministic: %s vs %s", plan.Fingerprint, again.Fingerprint)
	}
	req.Shapes = [][]int64{{2, 8}, {8, 8}}
	other, err := ResolveServingPlan(req)
	if err != nil {
		t.Fatal(err)
	}
	if other.Fingerprint == plan.Fingerprint {
		t.Fatal("shape change must change fingerprint")
	}
	req.Shapes = [][]int64{{1, 8}, {8, 8}}
	req.WeightFormat = "int4"
	quantized, err := ResolveServingPlan(req)
	if err != nil {
		t.Fatal(err)
	}
	if quantized.Fingerprint == plan.Fingerprint {
		t.Fatal("weight format change must change fingerprint")
	}
}

func TestResolveServingPlanUnsupportedOperation(t *testing.T) {
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	req := ServingPlanRequest{
		Identity:   planIdentity(),
		Shapes:     [][]int64{{1, 8}},
		Operations: []string{"matmul", "attention"},
		Policy:     BackendPolicy{Preferred: compute.BackendReference, UnsupportedOps: []string{"MATMUL"}},
		Candidates: []compute.Backend{ref},
	}
	_, err := ResolveServingPlan(req)
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("err = %v, want ErrUnsupportedOperation", err)
	}
}

func TestResolveServingPlanFallback(t *testing.T) {
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	req := ServingPlanRequest{
		Identity:   planIdentity(),
		Shapes:     [][]int64{{1, 8}},
		Operations: []string{"matmul"},
		Policy:     BackendPolicy{Preferred: compute.BackendBLAS, AllowFallback: true},
		Candidates: []compute.Backend{ref},
	}
	plan, err := ResolveServingPlan(req)
	if err != nil {
		t.Fatal(err)
	}
	if !plan.Decision.Fallback || plan.Decision.Selected != compute.BackendReference {
		t.Fatalf("decision = %+v, want explicit fallback to reference", plan.Decision)
	}
	if plan.Decision.FallbackCause == "" {
		t.Fatal("fallback cause must be recorded")
	}
	if plan.Fingerprint == "" {
		t.Fatal("fingerprint is empty")
	}
	req.Policy.AllowFallback = false
	if _, err := ResolveServingPlan(req); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("err = %v, want ErrUnsupportedBackend", err)
	}
}

func TestResolveServingPlanValidation(t *testing.T) {
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	valid := ServingPlanRequest{
		Identity:     planIdentity(),
		Shapes:       [][]int64{{1, 8}},
		Operations:   []string{"matmul"},
		WeightFormat: "f32",
		Policy:       BackendPolicy{Preferred: compute.BackendReference},
		Candidates:   []compute.Backend{ref},
	}
	cases := []struct {
		name   string
		mutate func(*ServingPlanRequest)
		want   error
	}{
		{"missing identity", func(r *ServingPlanRequest) { r.Identity = ModelIdentity{} }, errs.ErrInvalidArgument},
		{"negative dim", func(r *ServingPlanRequest) { r.Shapes = [][]int64{{-1, 8}} }, errs.ErrInvalidArgument},
		{"empty operation", func(r *ServingPlanRequest) { r.Operations = []string{" "} }, errs.ErrInvalidArgument},
		{"bad format", func(r *ServingPlanRequest) { r.WeightFormat = "int8/../x" }, errs.ErrInvalidArgument},
		{"no candidates", func(r *ServingPlanRequest) { r.Candidates = nil }, errs.ErrUnsupportedBackend},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := valid
			tc.mutate(&req)
			_, err := ResolveServingPlan(req)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}
	scalar := valid
	scalar.Shapes = [][]int64{{}}
	if _, err := ResolveServingPlan(scalar); err != nil {
		t.Fatalf("scalar shape must be accepted: %v", err)
	}
}

func TestServingPlanCache(t *testing.T) {
	cache, err := NewServingPlanCache(2)
	if err != nil {
		t.Fatal(err)
	}
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	base := ServingPlanRequest{
		Identity:   planIdentity(),
		Shapes:     [][]int64{{1, 8}},
		Operations: []string{"matmul"},
		Policy:     BackendPolicy{Preferred: compute.BackendReference},
		Candidates: []compute.Backend{ref},
	}
	first, err := cache.Resolve(base)
	if err != nil {
		t.Fatal(err)
	}
	second, err := cache.Resolve(base)
	if err != nil {
		t.Fatal(err)
	}
	if first.Fingerprint != second.Fingerprint {
		t.Fatal("cached plan fingerprint changed")
	}
	second.Operations[0] = "corrupted"
	third, err := cache.Resolve(base)
	if err != nil {
		t.Fatal(err)
	}
	if third.Operations[0] != "matmul" {
		t.Fatalf("cached plan mutated through returned slice: %v", third.Operations)
	}
	stats := cache.Stats()
	if stats.Misses != 1 || stats.Hits != 2 || stats.Entries != 1 {
		t.Fatalf("stats = %+v, want 1 miss, 2 hits, 1 entry", stats)
	}
	other := base
	other.Shapes = [][]int64{{2, 8}}
	if _, err := cache.Resolve(other); err != nil {
		t.Fatal(err)
	}
	thirdShape := base
	thirdShape.Shapes = [][]int64{{3, 8}}
	if _, err := cache.Resolve(thirdShape); err != nil {
		t.Fatal(err)
	}
	stats = cache.Stats()
	if stats.Entries != 2 || stats.Evicted != 1 {
		t.Fatalf("stats = %+v, want 2 entries and 1 eviction", stats)
	}
	invalid := base
	invalid.Identity = ModelIdentity{}
	if _, err := cache.Resolve(invalid); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err = %v, want ErrInvalidArgument", err)
	}
}

func TestServingPlanCacheKeyIncludesBackendChoice(t *testing.T) {
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	simd := fakeBackendKind{kind: compute.BackendSIMD, name: "simd"}
	base := ServingPlanRequest{
		Identity:   planIdentity(),
		Shapes:     [][]int64{{1, 8}},
		Operations: []string{"matmul"},
		Policy:     BackendPolicy{Preferred: compute.BackendReference, AllowFallback: true},
		Candidates: []compute.Backend{ref, simd},
	}
	key1, err := ServingPlanCacheKey(base)
	if err != nil {
		t.Fatal(err)
	}
	base.Candidates = []compute.Backend{ref}
	key2, err := ServingPlanCacheKey(base)
	if err != nil {
		t.Fatal(err)
	}
	if key1 == key2 {
		t.Fatal("candidate set must affect cache key")
	}
	base.Candidates = []compute.Backend{ref, simd}
	base.Policy.AllowFallback = false
	key3, err := ServingPlanCacheKey(base)
	if err != nil {
		t.Fatal(err)
	}
	if key3 == key1 {
		t.Fatal("fallback policy must affect cache key")
	}
}
