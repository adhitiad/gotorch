//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"
)

func executeFusedBinaryFloat32(ctx context.Context, spec KernelSpec, call Invocation, kernel func(context.Context, []float32, []float32, []float32) error) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readStagedOperandFloat32(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readStagedOperandFloat32(call.Inputs[1], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float32DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return kernel(ctx, outView[s:e], a[s:e], bb[s:e])
		})
	}
	dst := make([]float32, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return kernel(ctx, dst[s:e], a[s:e], bb[s:e])
	}); err != nil {
		return err
	}
	return writeSIMDFloat32(call.Outputs[0], dst)
}

// executeFusedBinaryFloat64 adalah pasangan float64 dari
// executeFusedBinaryFloat32.
func executeFusedBinaryFloat64(ctx context.Context, spec KernelSpec, call Invocation, kernel func(context.Context, []float64, []float64, []float64) error) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readStagedOperandFloat64(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readStagedOperandFloat64(call.Inputs[1], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float64DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return kernel(ctx, outView[s:e], a[s:e], bb[s:e])
		})
	}
	dst := make([]float64, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return kernel(ctx, dst[s:e], a[s:e], bb[s:e])
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeFusedAddReluFloat32 menjalankan fused_add_relu float32 kontigu.
func executeFusedAddReluFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat32(ctx, spec, call, simdFusedAddReluFloat32)
}

// executeFusedAddReluFloat64 adalah pasangan float64 dari
// executeFusedAddReluFloat32.
func executeFusedAddReluFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat64(ctx, spec, call, simdFusedAddReluFloat64)
}

// executeFusedAddSigmoidFloat32 menjalankan fused_add_sigmoid float32 kontigu.
func executeFusedAddSigmoidFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat32(ctx, spec, call, simdFusedAddSigmoidFloat32)
}

// executeFusedAddSigmoidFloat64 adalah pasangan float64 dari
// executeFusedAddSigmoidFloat32.
func executeFusedAddSigmoidFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	return executeFusedBinaryFloat64(ctx, spec, call, simdFusedAddSigmoidFloat64)
}

// executeFusedArithFloat32 menjalankan pola fused aritmetika tiga input
// (add_add, mul_add, mul_mul, elementwise_chain) dalam satu lintasan SIMD.
// Penulisan langsung ke view output hanya bila output tidak overlap dengan
// ketiga input; bila overlap, hasil dihitung ke buffer dst lalu ditulis.
func executeFusedArithFloat32(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readStagedOperandFloat32(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readStagedOperandFloat32(call.Inputs[1], count)
	if err != nil {
		return err
	}
	cc, err := readSIMDFloat32(call.Inputs[2], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float32DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[2].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdFusedArithFloat32(ctx, outView[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
		})
	}
	dst := make([]float32, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return simdFusedArithFloat32(ctx, dst[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
	}); err != nil {
		return err
	}
	return writeSIMDFloat32(call.Outputs[0], dst)
}

// executeFusedArithFloat64 adalah pasangan float64 dari
// executeFusedArithFloat32.
func executeFusedArithFloat64(ctx context.Context, spec KernelSpec, call Invocation) error {
	count, err := call.Outputs[0].Metadata.Numel()
	if err != nil {
		return err
	}
	if count < simdMinElements {
		return (&ReferenceCPUBackend{}).Execute(ctx, spec, call)
	}
	a, err := readStagedOperandFloat64(call.Inputs[0], count)
	if err != nil {
		return err
	}
	bb, err := readStagedOperandFloat64(call.Inputs[1], count)
	if err != nil {
		return err
	}
	cc, err := readSIMDFloat64(call.Inputs[2], count)
	if err != nil {
		return err
	}
	backend := &simdCPUBackend{}
	if outView, ok := float64DirectView(call.Outputs[0], count); ok &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[0].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[1].Storage) &&
		!storagesOverlap(call.Outputs[0].Storage, call.Inputs[2].Storage) {
		return backend.parallelFor(ctx, count, func(start, end int64) error {
			s, e := int(start), int(end)
			return simdFusedArithFloat64(ctx, outView[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
		})
	}
	dst := make([]float64, int(count))
	if err := backend.parallelFor(ctx, count, func(start, end int64) error {
		s, e := int(start), int(end)
		return simdFusedArithFloat64(ctx, dst[s:e], a[s:e], bb[s:e], cc[s:e], spec.Operation)
	}); err != nil {
		return err
	}
	return writeSIMDFloat64(call.Outputs[0], dst)
}

// executeConv2DSIMD menjalankan conv2d pada subset terdeklarasi (NCHW
// kontigu, f32/f64, stride (1,1), dilation (1,1), padding/groups bebas).
// Input dibaca sebagai slice kontigu lalu kernel SIMD per arsitektur mengisi
// output; mode di luar subset sudah ditolak Supports.
