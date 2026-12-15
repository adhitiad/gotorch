package inspect_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDispatchSnapshotReluSumMatchesSIMD menutup bukti dispatch-snapshot
// T48.2: pada build GOEXPERIMENT=simd dengan backend SIMD terdaftar,
// snapshot memilih SIMD untuk relu/sum/mean; tanpa SIMD (build normal atau
// CPU tak didukung) snapshot memilih reference tanpa fallback karena hanya
// reference yang terdaftar.
func TestDispatchSnapshotReluSumMatchesSIMD(t *testing.T) {
	requests := make([]inspect.DispatchRequest, 0, 6)
	for _, op := range []string{compute.OpReLU, compute.OpSum, compute.OpMean} {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			requests = append(requests, dispatchRequest(op, dt, tensor.LayoutContiguous))
		}
	}
	snapshot, err := inspect.Dispatch(inspect.DispatchConfig{Requests: requests})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	simdAvailable := compute.NewSIMDCPUBackend() != nil
	for index, probe := range snapshot.Probes {
		if probe.Selected == "" || len(probe.Problems) != 0 {
			t.Fatalf("probe %d = %+v, ingin backend terpilih tanpa problem", index, probe)
		}
		if simdAvailable {
			if probe.SelectedKind != "simd" || probe.Fallback {
				t.Fatalf("probe %d (%s/%s) = %+v, ingin SIMD tanpa fallback", index, probe.Operation, probe.DType, probe)
			}
			selected := false
			for _, backend := range probe.Backends {
				if backend.Selected {
					selected = true
					if !backend.Declared || backend.Coverage != compute.CoverageCPUExperimental.String() {
						t.Fatalf("probe %d backend terpilih = %+v, ingin declared experimental", index, backend)
					}
				}
			}
			if !selected {
				t.Fatalf("probe %d tidak menandai backend terpilih", index)
			}
			continue
		}
		if probe.SelectedKind != "reference" || probe.Fallback {
			t.Fatalf("probe %d (%s/%s) = %+v, ingin reference tanpa fallback tanpa SIMD terdaftar", index, probe.Operation, probe.DType, probe)
		}
	}
}
