package shader

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// BufferRole mengklasifikasikan asal buffer graph pada Program.
type BufferRole uint8

const (
	RoleInput BufferRole = iota + 1
	RoleConstant
	RoleTemporary
	RoleOutput
)

func (r BufferRole) String() string {
	switch r {
	case RoleInput:
		return "input"
	case RoleConstant:
		return "constant"
	case RoleTemporary:
		return "temporary"
	case RoleOutput:
		return "output"
	default:
		return "invalid"
	}
}

// Buffer adalah satu storage buffer logis pada Program. Initial hanya terisi
// untuk RoleConstant dalam representasi float32 little-endian.
type Buffer struct {
	ID      int
	ValueID compiler.ValueID
	DType   dtype.DType
	Shape   []int64
	Role    BufferRole
	Initial []float32
}

// BoundKernel mengikat satu kernel ke buffer Program. BufferIDs[i] adalah
// indeks Program.Buffers untuk binding ke-i kernel.
type BoundKernel struct {
	Kernel    Kernel
	BufferIDs []int
}

// ProgramOutput memetakan output marker OpOutput ke buffer sumbernya. ValueID
// adalah ID value output marker (kunci yang sama dengan RunCPU/RunEager);
// SourceValueID adalah value yang dialiaskan.
type ProgramOutput struct {
	ValueID       compiler.ValueID
	SourceValueID compiler.ValueID
	Buffer        int
	DType         dtype.DType
	Shape         []int64
}

// Program adalah hasil lowering satu compiler.Graph menjadi kernel shader
// portabel. Program tidak mengeksekusi apa pun.
type Program struct {
	Name    string
	Buffers []Buffer
	Kernels []BoundKernel
	Outputs []ProgramOutput
}

// LowerGraph menerjemahkan graph compiler yang tervalidasi menjadi Program
// shader untuk subset float32: add/sub/mul/div (dengan broadcast), relu,
// sigmoid, tanh, exp, log, sqrt, sum/mean penuh, dan matmul rank-2. Operator
// lain, dtype selain float32, shape nol-elemen, atau matmul ber-batch ditolak
// eksplisit dengan ErrUnsupportedOperation/ErrUnsupportedDType.
func LowerGraph(g *compiler.Graph) (*Program, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.Validate(); err != nil {
		return nil, err
	}
	p := &Program{Name: g.Name()}
	valueBuffer := make(map[compiler.ValueID]int, g.ValueLen())

	allocate := func(v *compiler.Value, role BufferRole, initial []float32) (int, error) {
		if v == nil {
			return 0, fmt.Errorf("%w: nil value", errs.ErrInvalidGraph)
		}
		if v.DType == dtype.Invalid || v.Shape == nil {
			return 0, fmt.Errorf("%w: value %d has unknown dtype/shape; run AssignInferredOutputs first", errs.ErrInvalidGraph, v.ID)
		}
		if v.DType != dtype.Float32 {
			return 0, fmt.Errorf("%w: value %d dtype %v; shader subset requires float32", errs.ErrUnsupportedDType, v.ID, v.DType)
		}
		if err := validateShape(v.Shape); err != nil {
			return 0, fmt.Errorf("value %d: %w", v.ID, err)
		}
		count, err := numel(v.Shape)
		if err != nil {
			return 0, err
		}
		if role == RoleConstant && int64(len(initial)) != count {
			return 0, fmt.Errorf("%w: constant value %d has %d elements, want %d", errs.ErrInvalidArgument, v.ID, len(initial), count)
		}
		if role != RoleConstant {
			initial = nil
		}
		id := len(p.Buffers)
		p.Buffers = append(p.Buffers, Buffer{
			ID:      id,
			ValueID: v.ID,
			DType:   v.DType,
			Shape:   cloneShape(v.Shape),
			Role:    role,
			Initial: append([]float32(nil), initial...),
		})
		valueBuffer[v.ID] = id
		return id, nil
	}

	constantFor := func(id compiler.ValueID) ([]float32, bool, error) {
		data, ok := g.GetConstantValue(id)
		if !ok {
			return nil, false, nil
		}
		if len(data) == 0 {
			return []float32{}, true, nil
		}
		out := make([]float32, len(data))
		for i, v := range data {
			out[i] = float32(v)
		}
		return out, true, nil
	}

	// Alokasikan seluruh external value (placeholder implisit maupun nilai
	// konstan yang disemai langsung di value map) terlebih dahulu.
	for _, v := range g.Values() {
		if v == nil || v.From != nil {
			continue
		}
		role := RoleInput
		var initial []float32
		if data, ok, err := constantFor(v.ID); err != nil {
			return nil, err
		} else if ok {
			role = RoleConstant
			initial = data
		}
		if _, err := allocate(v, role, initial); err != nil {
			return nil, err
		}
	}

	for _, n := range g.Nodes() {
		if n == nil {
			return nil, fmt.Errorf("%w: nil node", errs.ErrInvalidGraph)
		}
		if len(n.Outputs) != 1 {
			return nil, fmt.Errorf("%w: node %d (%s) expects exactly one output", errs.ErrUnsupportedOperation, n.ID, n.Op)
		}
		out := n.Outputs[0]
		switch n.Op {
		case compiler.OpPlaceholder:
			role := RoleInput
			var initial []float32
			if data, ok, err := constantFor(out.ID); err != nil {
				return nil, err
			} else if ok {
				role = RoleConstant
				initial = data
			}
			if _, err := allocate(out, role, initial); err != nil {
				return nil, err
			}
		case compiler.OpConstant:
			data, ok := g.GetConstantValue(out.ID)
			if !ok {
				return nil, fmt.Errorf("%w: constant node %d has no value data", errs.ErrInvalidArgument, n.ID)
			}
			initial := make([]float32, len(data))
			for i, v := range data {
				initial[i] = float32(v)
			}
			if _, err := allocate(out, RoleConstant, initial); err != nil {
				return nil, err
			}
		case compiler.OpOutput:
			if len(n.Inputs) != 1 || n.Inputs[0] == nil {
				return nil, fmt.Errorf("%w: output node %d requires one input", errs.ErrInvalidArgument, n.ID)
			}
			src := n.Inputs[0]
			bufferID, ok := valueBuffer[src.ID]
			if !ok {
				return nil, fmt.Errorf("%w: output node %d input %d has no producer buffer", errs.ErrInvalidGraph, n.ID, src.ID)
			}
			valueBuffer[out.ID] = bufferID
			p.Outputs = append(p.Outputs, ProgramOutput{
				ValueID:       out.ID,
				SourceValueID: src.ID,
				Buffer:        bufferID,
				DType:         out.DType,
				Shape:         cloneShape(out.Shape),
			})
		default:
			if err := lowerComputeNode(p, n, valueBuffer, allocate); err != nil {
				return nil, err
			}
		}
	}

	// Tandai buffer temporer yang diekspos sebagai output graph.
	for _, output := range p.Outputs {
		if output.Buffer < 0 || output.Buffer >= len(p.Buffers) {
			return nil, fmt.Errorf("%w: output buffer %d out of range", errs.ErrInvalidGraph, output.Buffer)
		}
		buf := &p.Buffers[output.Buffer]
		if buf.Role == RoleTemporary {
			buf.Role = RoleOutput
		}
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	return p, nil
}

func lowerComputeNode(
	p *Program,
	n *compiler.Node,
	valueBuffer map[compiler.ValueID]int,
	allocate func(*compiler.Value, BufferRole, []float32) (int, error),
) error {
	inputs := make([]int, len(n.Inputs))
	inValues := make([]*compiler.Value, len(n.Inputs))
	for i, in := range n.Inputs {
		if in == nil {
			return fmt.Errorf("%w: node %d (%s) input %d is nil", errs.ErrInvalidGraph, n.ID, n.Op, i)
		}
		bufID, ok := valueBuffer[in.ID]
		if !ok {
			return fmt.Errorf("%w: node %d (%s) input %d (value %d) has no producer buffer", errs.ErrInvalidGraph, n.ID, n.Op, i, in.ID)
		}
		inputs[i] = bufID
		inValues[i] = in
	}
	out := n.Outputs[0]
	outBuffer, err := allocate(out, RoleTemporary, nil)
	if err != nil {
		return fmt.Errorf("node %d (%s) output: %w", n.ID, n.Op, err)
	}
	name := fmt.Sprintf("k%d_%s", len(p.Kernels), n.Op)
	shape := func(v *compiler.Value) []int64 { return cloneShape(v.Shape) }
	var kernel Kernel
	switch n.Op {
	case compiler.OpAdd, compiler.OpSub, compiler.OpMul, compiler.OpDiv:
		if len(inValues) != 2 {
			return fmt.Errorf("%w: node %d (%s) expects 2 inputs", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		var op Op
		switch n.Op {
		case compiler.OpAdd:
			op = OpAdd
		case compiler.OpSub:
			op = OpSub
		case compiler.OpMul:
			op = OpMul
		default:
			op = OpDiv
		}
		kernel, err = NewElementwiseKernel(name, op, shape(inValues[0]), shape(inValues[1]), shape(out))
	case compiler.OpRelu, compiler.OpSigmoid, compiler.OpTanh, compiler.OpExp, compiler.OpLog, compiler.OpSqrt:
		if len(inValues) != 1 {
			return fmt.Errorf("%w: node %d (%s) expects 1 input", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		var op Op
		switch n.Op {
		case compiler.OpRelu:
			op = OpRelu
		case compiler.OpSigmoid:
			op = OpSigmoid
		case compiler.OpTanh:
			op = OpTanh
		case compiler.OpExp:
			op = OpExp
		case compiler.OpLog:
			op = OpLog
		default:
			op = OpSqrt
		}
		kernel, err = NewUnaryKernel(name, op, shape(inValues[0]), shape(out))
	case compiler.OpSum, compiler.OpMean:
		if len(inValues) != 1 {
			return fmt.Errorf("%w: node %d (%s) expects 1 input", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		op := OpSum
		if n.Op == compiler.OpMean {
			op = OpMean
		}
		kernel, err = NewReduceKernel(name, op, shape(inValues[0]), shape(out))
	case compiler.OpMatMul:
		if len(inValues) != 2 {
			return fmt.Errorf("%w: node %d (%s) expects 2 inputs", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		kernel, err = NewMatMulKernel(name, shape(inValues[0]), shape(inValues[1]), shape(out))
	default:
		return fmt.Errorf("%w: op %q (node %d) is not supported by shader lowering", errs.ErrUnsupportedOperation, n.Op, n.ID)
	}
	if err != nil {
		return fmt.Errorf("node %d (%s): %w", n.ID, n.Op, err)
	}
	bufferIDs := append([]int(nil), inputs...)
	bufferIDs = append(bufferIDs, outBuffer)
	if len(bufferIDs) != len(kernel.Bindings) {
		return fmt.Errorf("%w: node %d (%s) binding count mismatch", errs.ErrInvalidGraph, n.ID, n.Op)
	}
	p.Kernels = append(p.Kernels, BoundKernel{Kernel: kernel, BufferIDs: bufferIDs})
	return nil
}

// Validate memeriksa konsistensi Program sebelum emit atau eksekusi.
func (p *Program) Validate() error {
	if p == nil {
		return fmt.Errorf("%w: nil shader program", errs.ErrInvalidArgument)
	}
	if len(p.Kernels) > 1<<16 {
		return fmt.Errorf("%w: too many kernels (%d)", errs.ErrInvalidArgument, len(p.Kernels))
	}
	names := make(map[string]bool, len(p.Kernels))
	for i := range p.Buffers {
		buf := &p.Buffers[i]
		if buf.ID != i {
			return fmt.Errorf("%w: buffer index %d has ID %d", errs.ErrInvalidGraph, i, buf.ID)
		}
		if buf.DType != dtype.Float32 {
			return fmt.Errorf("%w: buffer %d dtype %v", errs.ErrUnsupportedDType, i, buf.DType)
		}
		if err := validateShape(buf.Shape); err != nil {
			return fmt.Errorf("buffer %d: %w", i, err)
		}
		if buf.Role < RoleInput || buf.Role > RoleOutput {
			return fmt.Errorf("%w: buffer %d has invalid role %d", errs.ErrInvalidGraph, i, buf.Role)
		}
		if buf.Role == RoleConstant {
			count, err := numel(buf.Shape)
			if err != nil {
				return err
			}
			if int64(len(buf.Initial)) != count {
				return fmt.Errorf("%w: buffer %d initial has %d elements, want %d", errs.ErrInvalidArgument, i, len(buf.Initial), count)
			}
		} else if len(buf.Initial) != 0 {
			return fmt.Errorf("%w: buffer %d role %s must not carry initial data", errs.ErrInvalidArgument, i, buf.Role)
		}
	}
	for i := range p.Kernels {
		bk := &p.Kernels[i]
		if err := bk.Kernel.Validate(); err != nil {
			return fmt.Errorf("kernel %d: %w", i, err)
		}
		if names[bk.Kernel.Name] {
			return fmt.Errorf("%w: duplicate kernel name %q", errs.ErrInvalidGraph, bk.Kernel.Name)
		}
		names[bk.Kernel.Name] = true
		if len(bk.BufferIDs) != len(bk.Kernel.Bindings) {
			return fmt.Errorf("%w: kernel %q has %d buffer IDs for %d bindings",
				errs.ErrInvalidGraph, bk.Kernel.Name, len(bk.BufferIDs), len(bk.Kernel.Bindings))
		}
		for j, bufID := range bk.BufferIDs {
			if bufID < 0 || bufID >= len(p.Buffers) {
				return fmt.Errorf("%w: kernel %q binding %d references buffer %d", errs.ErrInvalidGraph, bk.Kernel.Name, j, bufID)
			}
			buf := &p.Buffers[bufID]
			binding := bk.Kernel.Bindings[j]
			if len(buf.Shape) != len(binding.Shape) {
				return fmt.Errorf("%w: kernel %q binding %d shape rank mismatch", errs.ErrInvalidShape, bk.Kernel.Name, j)
			}
			for d := range buf.Shape {
				if buf.Shape[d] != binding.Shape[d] {
					return fmt.Errorf("%w: kernel %q binding %d shape %v != buffer shape %v",
						errs.ErrInvalidShape, bk.Kernel.Name, j, binding.Shape, buf.Shape)
				}
			}
		}
	}
	for _, output := range p.Outputs {
		if output.Buffer < 0 || output.Buffer >= len(p.Buffers) {
			return fmt.Errorf("%w: output buffer %d out of range", errs.ErrInvalidGraph, output.Buffer)
		}
		if output.DType != dtype.Float32 {
			return fmt.Errorf("%w: output value %d dtype %v", errs.ErrUnsupportedDType, output.ValueID, output.DType)
		}
		if err := validateShape(output.Shape); err != nil {
			return fmt.Errorf("output value %d: %w", output.ValueID, err)
		}
	}
	return nil
}
