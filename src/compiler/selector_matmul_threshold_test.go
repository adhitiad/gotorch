package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestSIMDMatMulSelectionRequiresMeasuredWork menegakkan ambang matmul SIMD
// dari pengukuran T49.2 §10: pada 64x64 (262.144 MAC) SIMD terukur lebih
// lambat dari Pure Go sehingga selector harus memilih Reference; pada 256x256
// (16.777.216 MAC) SIMD boleh dipilih. Batched rank-3 tidak terkena ambang
// rank-2 karena terukur ~24x lebih cepat.
func TestSIMDMatMulSelectionRequiresMeasuredWork(t *testing.T) {
	cpu := accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
	selector := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	spec := compute.KernelSpec{Operation: compute.OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}

	cases := []struct {
		name string
		out  []int64
		ins  [][]int64
		want compute.BackendKind
	}{
		{"64x64 below threshold", []int64{64, 64}, [][]int64{{64, 64}, {64, 64}}, compute.BackendReference},
		{"256x256 at break-even", []int64{256, 256}, [][]int64{{256, 256}, {256, 256}}, compute.BackendSIMD},
		{"batched rank-3 not gated", []int64{8, 8, 8}, [][]int64{{8, 8, 8}, {8, 8, 8}}, compute.BackendSIMD},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := selector.selectForInvocation(spec, cpu, tc.out, tc.ins)
			if err != nil {
				t.Fatalf("selectForInvocation: %v", err)
			}
			if got != tc.want {
				t.Fatalf("backend = %v, want %v", got, tc.want)
			}
		})
	}
}
