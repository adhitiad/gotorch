package compiler

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CPUExecutor executes compiled graph steps on CPU backends through the compute
// registry. It supports the compiler op set that maps to implemented CPU compute
// kernels and handles graph marker/fused ops explicitly.
//
// The executor is safe for sequential use by one ExecutionEngine.Run call. It
// does not retain tensor values after Execute returns beyond writing outputs.
// Dengan MemoryPlan terlampir (WithMemoryPlan), executor juga menahan
// template storage per slot allocator sampai Close; handle yang diserahkan
// ke engine adalah retain independen atas storage tersebut.
type CPUExecutor struct {
	plan      *ExecutionPlan
	registry  *compute.Registry
	constants map[ValueID]*tensor.Tensor
	// constantsMu melindungi peta constants: LoadConstants menulis,
	// executeConstant membaca, dan Close mengosongkan — ketiganya dapat
	// berjalan konkuren (mis. Close pada jalur cancel) dan akses tak
	// terlindungi adalah fatal error concurrent map access.
	constantsMu sync.RWMutex
	// workspaceBudget adalah batas workspace per-invocation dalam byte;
	// nol berarti tanpa batas. Workspace adalah scratch internal kernel
	// yang hidup hanya selama satu panggilan Execute.
	workspaceBudget int64
	// memPlan, slots, dan remaining adalah keadaan reuse slot MemoryPlan
	// (cpu_executor_slots.go); slotMu melindungi semuanya. slotPool adalah
	// pool template (slot_template_pool.go): milik executor sendiri
	// (slotPoolOwned) atau bersama milik Session; heldTemplates mencatat
	// kunci yang sedang disewa executor ini dari pool.
	memPlan       *MemoryPlan
	slotMu        sync.Mutex
	slots         map[int64]*slotBuffer
	slotCaps      map[int64]slotCapacity
	remaining     map[ValueID]int
	slotPool      *slotTemplatePool
	slotPoolOwned bool
	heldTemplates map[slotTemplateKey]struct{}
	stepIndexByID map[NodeID]int
}

// WithMaxWorkspaceBytes menetapkan batas workspace per-invocation dan
// mengembalikan executor yang sama untuk chaining. Step yang workspace
// rencananya melebihi batas ditolak sebelum dispatch.
func (e *CPUExecutor) WithMaxWorkspaceBytes(limit int64) *CPUExecutor {
	if e != nil {
		e.workspaceBudget = limit
	}
	return e
}

// NewCPUExecutor creates an executor that dispatches to backends registered in
// registry. The plan provides output metadata needed to allocate result tensors.
func NewCPUExecutor(plan *ExecutionPlan, registry *compute.Registry) (*CPUExecutor, error) {
	if plan == nil || registry == nil {
		return nil, fmt.Errorf("%w: plan and registry are required", errs.ErrInvalidArgument)
	}
	return &CPUExecutor{plan: plan, registry: registry, constants: make(map[ValueID]*tensor.Tensor)}, nil
}

// NewDefaultCPUExecutor creates an executor backed by the default CPU registry.
func NewDefaultCPUExecutor(plan *ExecutionPlan) (*CPUExecutor, error) {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		return nil, err
	}
	return NewCPUExecutor(plan, registry)
}

// LoadConstants seeds constant tensors from a graph. It is optional when
// constant values are provided via ExecutionEngine.SetInputValue.
func (e *CPUExecutor) LoadConstants(g *Graph) error {
	if e == nil {
		return fmt.Errorf("%w: nil cpu executor", errs.ErrInvalidArgument)
	}
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	e.constantsMu.Lock()
	if e.constants == nil {
		e.constants = make(map[ValueID]*tensor.Tensor)
	}
	e.constantsMu.Unlock()
	for _, vid := range g.SortedValueIDs() {
		data, ok := g.GetConstantValue(vid)
		if !ok {
			continue
		}
		v, ok := g.Value(vid)
		if !ok {
			return fmt.Errorf("%w: constant value %d not found", errs.ErrValueNotFound, vid)
		}
		// Constants are stored as []float64; convert to the target dtype.
		t, err := constantTensor(v.DType, v.Shape, data)
		if err != nil {
			return fmt.Errorf("constant value %d: %w", vid, err)
		}
		e.constantsMu.Lock()
		e.constants[vid] = t
		e.constantsMu.Unlock()
	}
	return nil
}

// Close releases constant tensors loaded by LoadConstants and any slot
// templates held for MemoryPlan reuse. Handles already handed to an engine
// keep their own retains and stay valid.
func (e *CPUExecutor) Close() error {
	if e == nil {
		return nil
	}
	e.releaseSlotTemplates()
	// Ambil snapshot dan kosongkan peta di bawah lock, lalu tutup tensor
	// di luar lock: Execute konkuren membaca peta yang sama.
	e.constantsMu.Lock()
	snapshot := e.constants
	e.constants = nil
	e.constantsMu.Unlock()
	if len(snapshot) == 0 {
		return nil
	}
	var firstErr error
	for id, t := range snapshot {
		if t == nil {
			continue
		}
		if err := t.Close(); err != nil && firstErr == nil {
			firstErr = fmt.Errorf("close constant %d: %w", id, err)
		}
	}
	return firstErr
}

// Execute menjalankan satu step; setelah sukses, pembukuan lease slot
// diperbarui (consumer step ini selesai).
func (e *CPUExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	err := e.executeStep(ctx, step, inputs, outputs)
	if err == nil {
		e.noteStepConsumed(step)
	}
	return err
}

func (e *CPUExecutor) executeStep(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if e == nil || e.plan == nil || e.registry == nil {
		return fmt.Errorf("%w: nil cpu executor", errs.ErrInvalidArgument)
	}
	if step == nil {
		return fmt.Errorf("%w: nil step", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	switch step.Op {
	case OpConstant:
		return e.executeConstant(step, inputs, outputs)
	case OpPlaceholder, OpOutput:
		return e.executePassthrough(step, inputs, outputs)
	case OpGather:
		return e.executeGather(step, inputs, outputs)
	case OpTranspose:
		// Transpose rank-2 swap sebagai view metadata tanpa salinan
		// (lihat executeTransposeRank2View); pola lain tetap lewat
		// dispatch compute biasa.
		if handled, err := e.executeTransposeRank2View(step, inputs, outputs); handled {
			return err
		}
		return e.executeComputeOp(ctx, step, inputs, outputs)
	case OpAdd, OpSub, OpMul, OpDiv, OpMatMul, OpRelu, OpSigmoid, OpTanh, OpExp, OpLog, OpSqrt,
		OpSum, OpMean, OpSumAxes, OpMeanAxes, OpReshape, OpConv2D, OpSoftmax, OpConcat,
		"fused_add_relu", "fused_add_sigmoid", "fused_add_add", "fused_mul_add", "fused_mul_mul",
		"fused_elementwise_chain", "fused_matmul_relu":
		// Fused ops dispatch langsung ke kernel reference tereksekusi
		// (satu dispatch per step, tanpa tensor intermediate).
		return e.executeComputeOp(ctx, step, inputs, outputs)
	default:
		// Fallback for any other compute-supported op name.
		if isComputeOp(string(step.Op)) {
			return e.executeComputeOp(ctx, step, inputs, outputs)
		}
		return fmt.Errorf("%w: cpu executor does not support op %q", errs.ErrUnsupportedOperation, step.Op)
	}
}

// executeTransposeRank2View mengeksekusi transpose rank-2 dengan
// permutasi swap [1,0] sebagai view tensor atas storage input yang
// sama (tanpa salinan), untuk pola lowering Linear
// Transpose(weight)→MatMul. Profil T48.4 menunjukkan salinan
// transpose per langkah mendominasi decode compiled (82% cum):
// sebagai view, matmul konsumen membaca B tertranspos langsung
// lewat kernel typed compute; konsumen lain tetap benar karena
// jalur compute generik menerima input strided. Nilai logis view
// identik dengan salinan transpose, sehingga paritas numerik
// terhadap graph lama terjaga bit-for-bit pada konsumen matmul.
// handled=false berarti syarat pola tidak terpenuhi dan pemanggil
// wajib memakai dispatch compute biasa (termasuk error kanonisnya).
func (e *CPUExecutor) executeTransposeRank2View(step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) (bool, error) {
	if len(step.Inputs) != 1 || len(step.Outputs) != 1 {
		return false, nil
	}
	spec := stepKernelSpec(step)
	if len(spec.Axes) != 2 || spec.Axes[0] != 1 || spec.Axes[1] != 0 {
		return false, nil
	}
	v, ok := inputs[step.Inputs[0]]
	if !ok {
		return false, nil
	}
	in, ok := v.(*tensor.Tensor)
	if !ok {
		return false, nil
	}
	meta, err := in.Metadata()
	if err != nil {
		return false, nil
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 {
		return false, nil
	}
	if info, ok := e.plan.values[step.Outputs[0]]; ok && info != nil {
		wantDims := []int64{dims[1], dims[0]}
		if meta.DType() != info.DType || !kernelDimsEqual(info.Shape, wantDims) {
			return false, nil
		}
	}
	view, err := in.Transpose()
	if err != nil {
		return false, nil
	}
	outputs[step.Outputs[0]] = view
	return true, nil
}

func (e *CPUExecutor) executeConstant(step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	// Constant may be provided as seeded input, or from loaded graph constants.
	if len(step.Inputs) > 0 {
		return e.executePassthrough(step, inputs, outputs)
	}
	if len(step.Outputs) == 0 {
		return fmt.Errorf("%w: constant step %d has no outputs", errs.ErrInvalidArgument, step.ID)
	}
	if v, ok := inputs[step.Outputs[0]]; ok {
		for _, outID := range step.Outputs {
			outputs[outID] = v
		}
		return nil
	}
	e.constantsMu.RLock()
	t, ok := e.constants[step.Outputs[0]]
	e.constantsMu.RUnlock()
	if ok {
		for _, outID := range step.Outputs {
			outputs[outID] = t
		}
		return nil
	}
	return fmt.Errorf("%w: constant value for step %d output %d not provided", errs.ErrInvalidArgument, step.ID, step.Outputs[0])
}

func (e *CPUExecutor) executePassthrough(step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if len(step.Inputs) == 0 {
		// Step tanpa input (mis. OpPlaceholder eksplisit) membawa nilai
		// yang di-seed pemanggil dengan kunci output value, sama seperti
		// jalur konstanta pada executeConstant.
		if len(step.Outputs) > 0 {
			if v, ok := inputs[step.Outputs[0]]; ok {
				for _, outID := range step.Outputs {
					outputs[outID] = v
				}
				return nil
			}
		}
		return fmt.Errorf("%w: step %d (%s) has no inputs", errs.ErrInvalidArgument, step.ID, step.Op)
	}
	v, ok := inputs[step.Inputs[0]]
	if !ok {
		return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, step.Inputs[0])
	}
	for _, outID := range step.Outputs {
		outputs[outID] = v
	}
	return nil
}

func (e *CPUExecutor) executeComputeOp(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	inTensors := make([]*tensor.Tensor, 0, len(step.Inputs))
	for _, inID := range step.Inputs {
		v, ok := inputs[inID]
		if !ok {
			return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
		}
		t, ok := v.(*tensor.Tensor)
		if !ok {
			return fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, inID)
		}
		inTensors = append(inTensors, t)
	}
	outTensor, err := e.allocDispatchOutput(step)
	if err != nil {
		return err
	}
	if err := e.validateProducedTensors(step, inTensors, outTensor); err != nil {
		_ = outTensor.Close()
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	if e.workspaceBudget > 0 && step.Metadata.WorkspaceBytes > e.workspaceBudget {
		_ = outTensor.Close()
		return fmt.Errorf("%w: step %d (%s) workspace %d bytes exceeds budget %d bytes", errs.ErrInvalidArgument, step.ID, step.Op, step.Metadata.WorkspaceBytes, e.workspaceBudget)
	}
	if err := e.runCompute(ctx, stepKernelSpec(step), step.Backend, inTensors, outTensor); err != nil {
		_ = outTensor.Close()
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = outTensor
	}
	return nil
}

func (e *CPUExecutor) allocOutput(step *ExecutionStep) (*tensor.Tensor, error) {
	if len(step.Outputs) == 0 {
		return nil, fmt.Errorf("%w: step %d has no outputs", errs.ErrInvalidArgument, step.ID)
	}
	return e.allocLike(step.Outputs[0])
}

func (e *CPUExecutor) allocLike(id ValueID) (*tensor.Tensor, error) {
	info, ok := e.plan.values[id]
	if !ok || info == nil {
		return nil, fmt.Errorf("%w: output value %d not found in plan", errs.ErrInvalidArgument, id)
	}
	t, err := tensor.NewTensor(info.DType, info.Shape...)
	if err != nil {
		return nil, fmt.Errorf("alloc output value %d: %w", id, err)
	}
	return t, nil
}

// validateProducedTensors memeriksa metadata tensor terhadap plan sebelum
// dispatch. Hanya value terproduksi yang shape/dtype/layout-nya tercatat di
// plan yang dibandingkan di sini; input eksternal divalidasi melalui
// ValidateKernelArguments dan pemeriksaan Supports backend.
func (e *CPUExecutor) validateProducedTensors(step *ExecutionStep, ins []*tensor.Tensor, out *tensor.Tensor) error {
	for i, inID := range step.Inputs {
		info, ok := e.plan.values[inID]
		if !ok || info == nil {
			continue
		}
		meta, err := ins[i].Metadata()
		if err != nil {
			return fmt.Errorf("input %d: %w", i, err)
		}
		if meta.DType() != info.DType || !kernelDimsEqual(meta.Shape().Dims(), info.Shape) {
			return fmt.Errorf("%w: step %d input value %d tensor metadata does not match plan", errs.ErrInvalidArgument, step.ID, inID)
		}
	}
	if len(step.Outputs) == 0 {
		return nil
	}
	info, ok := e.plan.values[step.Outputs[0]]
	if !ok || info == nil {
		return nil
	}
	meta, err := out.Metadata()
	if err != nil {
		return fmt.Errorf("output: %w", err)
	}
	if meta.DType() != info.DType || !kernelDimsEqual(meta.Shape().Dims(), info.Shape) || meta.Layout() != info.Layout {
		return fmt.Errorf("%w: step %d output tensor metadata does not match plan value %d", errs.ErrInvalidArgument, step.ID, step.Outputs[0])
	}
	return nil
}

func kernelDimsEqual(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// stepKernelSpec mengembalikan KernelSpec plan untuk satu step, melengkapi
// field kosong dari op/label step agar step yang dibangun manual tetap
// dapat didispatch.
func stepKernelSpec(step *ExecutionStep) compute.KernelSpec {
	spec := step.Kernel
	if spec.Operation == "" {
		spec.Operation = string(step.Op)
	}
	if !spec.Layout.Valid() {
		spec.Layout = tensor.LayoutContiguous
	}
	return spec
}

func (e *CPUExecutor) buildKernelCall(spec compute.KernelSpec, ins []*tensor.Tensor, out *tensor.Tensor) (compute.KernelSpec, compute.Invocation, error) {
	inArgs := make([]compute.Argument, 0, len(ins))
	for i, in := range ins {
		arg, err := tensorArgument(in)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Errorf("input %d: %w", i, err)
		}
		inArgs = append(inArgs, arg)
	}
	outArg, err := tensorArgument(out)
	if err != nil {
		return compute.KernelSpec{}, compute.Invocation{}, fmt.Errorf("output: %w", err)
	}
	spec.DType = outArg.Metadata.DType()
	call := compute.Invocation{Inputs: inArgs, Outputs: []compute.Argument{outArg}}
	return spec, call, nil
}

func (e *CPUExecutor) runCompute(ctx context.Context, spec compute.KernelSpec, preferred compute.BackendKind, ins []*tensor.Tensor, out *tensor.Tensor) error {
	spec, call, err := e.buildKernelCall(spec, ins, out)
	if err != nil {
		return err
	}
	// Validasi argumen dan storage offset sebelum dispatch apa pun.
	if err := ValidateKernelArguments(spec, call); err != nil {
		return err
	}
	// Backend pilihan selector plan dicoba lebih dulu; backend lain dalam
	// urutan precedence registry menjadi fallback deterministik bila
	// invokasi konkret tidak didukung backend pilihan.
	return e.registry.ExecuteWithBackendPreference(ctx, preferred, spec, call)
}
