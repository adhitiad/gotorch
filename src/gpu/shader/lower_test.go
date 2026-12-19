package shader

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func mustValue(t *testing.T, g *compiler.Graph, dt dtype.DType, shape ...int64) *compiler.Value {
	t.Helper()
	v, err := g.AddValue(dt, shape)
	if err != nil {
		t.Fatalf("AddValue(%v, %v): %v", dt, shape, err)
	}
	return v
}

func mustNode(t *testing.T, g *compiler.Graph, op compiler.OpType, inputs ...*compiler.Value) *compiler.Node {
	t.Helper()
	n, err := g.AddNode(op, inputs...)
	if err != nil {
		t.Fatalf("AddNode(%s): %v", op, err)
	}
	return n
}

func mustAssign(t *testing.T, g *compiler.Graph) {
	t.Helper()
	if err := compiler.AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
}

func mustLower(t *testing.T, g *compiler.Graph) *Program {
	t.Helper()
	p, err := LowerGraph(g)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	return p
}

func TestLowerGraphModelSubset(t *testing.T) {
	// MLP: relu(x @ w1 + b1) @ w2, lalu skalar mean(sum(relu(...))) pada cabang
	// terpisah untuk menguji beberapa output dan seluruh kelas op.
	g := compiler.NewGraph("shader-mlp")
	x := mustValue(t, g, dtype.Float32, 1, 2)
	w1 := mustValue(t, g, dtype.Float32, 2, 2)
	b1 := mustValue(t, g, dtype.Float32, 1, 2)
	w2 := mustValue(t, g, dtype.Float32, 2, 1)
	mm1 := mustNode(t, g, compiler.OpMatMul, x, w1)
	add := mustNode(t, g, compiler.OpAdd, mm1.Outputs[0], b1)
	relu := mustNode(t, g, compiler.OpRelu, add.Outputs[0])
	mm2 := mustNode(t, g, compiler.OpMatMul, relu.Outputs[0], w2)
	div := mustNode(t, g, compiler.OpDiv, mm2.Outputs[0], b1)
	sub := mustNode(t, g, compiler.OpSub, div.Outputs[0], mm2.Outputs[0])
	mul := mustNode(t, g, compiler.OpMul, sub.Outputs[0], b1)
	out1 := mustNode(t, g, compiler.OpOutput, mul.Outputs[0])
	sum := mustNode(t, g, compiler.OpSum, out1.Inputs[0])
	mean := mustNode(t, g, compiler.OpMean, sum.Outputs[0])
	out2 := mustNode(t, g, compiler.OpOutput, mean.Outputs[0])
	mustAssign(t, g)

	p := mustLower(t, g)
	if len(p.Outputs) != 2 {
		t.Fatalf("outputs = %d, want 2", len(p.Outputs))
	}
	if p.Outputs[0].ValueID != out1.Outputs[0].ID || p.Outputs[1].ValueID != out2.Outputs[0].ID {
		t.Fatalf("unexpected output marker IDs: %+v", p.Outputs)
	}
	if got := p.Outputs[1].Shape; len(got) != 0 || got == nil {
		t.Fatalf("reduce output shape = %v, want non-nil empty", got)
	}
	if len(p.Kernels) != 9 {
		t.Fatalf("kernels = %d, want 9", len(p.Kernels))
	}
	wantOps := []Op{OpMatMul, OpAdd, OpRelu, OpMatMul, OpDiv, OpSub, OpMul, OpSum, OpMean}
	for i, want := range wantOps {
		if p.Kernels[i].Kernel.Op != want {
			t.Fatalf("kernel %d op = %s, want %s", i, p.Kernels[i].Kernel.Op, want)
		}
	}
	// Output pertama adalah buffer temporer yang ditandai RoleOutput setelah
	// lowering; sum/mean menambah kernel reduksi terpisah.
	if p.Buffers[p.Outputs[0].Buffer].Role != RoleOutput {
		t.Fatalf("output buffer role = %s, want output", p.Buffers[p.Outputs[0].Buffer].Role)
	}
	if p.Buffers[p.Outputs[1].Buffer].Role != RoleOutput {
		t.Fatalf("second output buffer role = %s, want output", p.Buffers[p.Outputs[1].Buffer].Role)
	}
	if len(p.Kernels[1].Kernel.Bindings[0].Shape) != 2 ||
		!shapesEqual(p.Kernels[1].Kernel.Bindings[0].Shape, []int64{1, 2}) ||
		!shapesEqual(p.Kernels[1].Kernel.Bindings[2].Shape, []int64{1, 2}) {
		t.Fatalf("add binding shapes unexpected: %+v", p.Kernels[1].Kernel.Bindings)
	}
	fp1, err := p.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint: %v", err)
	}
	p2 := mustLower(t, g)
	fp2, err := p2.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint second: %v", err)
	}
	if fp1 != fp2 || len(fp1) != 64 {
		t.Fatalf("fingerprint not deterministic: %q vs %q", fp1, fp2)
	}
	// Pastikan FP peka terhadap isi program.
	p3 := mustLower(t, g)
	p3.Kernels[0].Kernel.Name = "renamed"
	fp3, err := p3.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint p3: %v", err)
	}
	if fp3 == fp1 {
		t.Fatal("fingerprint ignored kernel rename")
	}
}

func TestLowerGraphConstantAndAliasedOutputs(t *testing.T) {
	g := compiler.NewGraph("shader-constants")
	x := mustValue(t, g, dtype.Float32, 2, 2)
	cnode := mustNode(t, g, compiler.OpConstant)
	cout := cnode.Outputs[0]
	cout.DType = dtype.Float32
	cout.Shape = []int64{2, 2}
	if err := g.SetConstantValue(cout.ID, []float64{1.5, -2, 0.25, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	add := mustNode(t, g, compiler.OpAdd, x, cout)
	outA := mustNode(t, g, compiler.OpOutput, add.Outputs[0])
	// Nilai yang sama dipakai sebagai input kernel kedua agar satu buffer
	// logis dirujuk dua kali (sharing), tanpa melanggar invariant satu
	// penanda output per value.
	tanhNode := mustNode(t, g, compiler.OpTanh, add.Outputs[0])
	mustNode(t, g, compiler.OpOutput, tanhNode.Outputs[0])
	mustAssign(t, g)

	p := mustLower(t, g)
	if len(p.Outputs) != 2 {
		t.Fatalf("outputs = %d, want 2", len(p.Outputs))
	}
	if p.Outputs[0].ValueID != outA.Outputs[0].ID {
		t.Fatalf("output marker IDs not preserved")
	}
	if p.Outputs[0].SourceValueID != add.Outputs[0].ID {
		t.Fatalf("output source = %d, want %d", p.Outputs[0].SourceValueID, add.Outputs[0].ID)
	}
	// Buffer add harus dirujuk oleh kernel add (sebagai output) dan kernel
	// tanh (sebagai input): bukti sharing buffer logis.
	var addOut, tanhIn = -1, -1
	for _, bk := range p.Kernels {
		if bk.Kernel.Op == OpAdd {
			addOut = bk.BufferIDs[len(bk.BufferIDs)-1]
		}
		if bk.Kernel.Op == OpTanh {
			tanhIn = bk.BufferIDs[0]
		}
	}
	if addOut < 0 || tanhIn < 0 || addOut != tanhIn {
		t.Fatalf("buffer sharing broken: addOut=%d tanhIn=%d", addOut, tanhIn)
	}
	if p.Outputs[0].Buffer != addOut {
		t.Fatalf("output buffer = %d, want %d", p.Outputs[0].Buffer, addOut)
	}
	var constant *Buffer
	inputs := 0
	for i := range p.Buffers {
		switch p.Buffers[i].Role {
		case RoleConstant:
			constant = &p.Buffers[i]
		case RoleInput:
			inputs++
		}
	}
	if inputs != 1 {
		t.Fatalf("input buffers = %d, want 1", inputs)
	}
	if constant == nil {
		t.Fatal("missing constant buffer")
	}
	want := []float32{1.5, -2, 0.25, 4}
	if len(constant.Initial) != len(want) {
		t.Fatalf("constant initial = %v, want %v", constant.Initial, want)
	}
	for i := range want {
		if constant.Initial[i] != want[i] {
			t.Fatalf("constant initial[%d] = %v, want %v", i, constant.Initial[i], want[i])
		}
	}
}

func TestLowerGraphRejectsUnsupported(t *testing.T) {
	t.Run("nil graph", func(t *testing.T) {
		_, err := LowerGraph(nil)
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("err = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("unsupported op softmax", func(t *testing.T) {
		g := compiler.NewGraph("softmax")
		x := mustValue(t, g, dtype.Float32, 2, 3)
		n, err := g.AddNodeWithAttrs(compiler.OpSoftmax, compiler.NodeAttrs{compiler.AttrAxis: 1}, x)
		if err != nil {
			t.Fatalf("AddNodeWithAttrs: %v", err)
		}
		mustNode(t, g, compiler.OpOutput, n.Outputs[0])
		mustAssign(t, g)
		_, err = LowerGraph(g)
		if !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("err = %v, want ErrUnsupportedOperation", err)
		}
	})
	t.Run("unsupported dtype float64", func(t *testing.T) {
		g := compiler.NewGraph("float64")
		x := mustValue(t, g, dtype.Float64, 2, 2)
		n := mustNode(t, g, compiler.OpRelu, x)
		mustNode(t, g, compiler.OpOutput, n.Outputs[0])
		mustAssign(t, g)
		_, err := LowerGraph(g)
		if !errors.Is(err, errs.ErrUnsupportedDType) {
			t.Fatalf("err = %v, want ErrUnsupportedDType", err)
		}
	})
	t.Run("batched matmul", func(t *testing.T) {
		g := compiler.NewGraph("batched-matmul")
		a := mustValue(t, g, dtype.Float32, 2, 2, 2)
		b := mustValue(t, g, dtype.Float32, 2, 2)
		n := mustNode(t, g, compiler.OpMatMul, a, b)
		mustNode(t, g, compiler.OpOutput, n.Outputs[0])
		mustAssign(t, g)
		_, err := LowerGraph(g)
		if !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("err = %v, want ErrUnsupportedOperation", err)
		}
	})
	t.Run("uninferred graph", func(t *testing.T) {
		g := compiler.NewGraph("uninferred")
		x := mustValue(t, g, dtype.Float32, 2)
		n := mustNode(t, g, compiler.OpRelu, x)
		mustNode(t, g, compiler.OpOutput, n.Outputs[0])
		_, err := LowerGraph(g)
		if !errors.Is(err, errs.ErrInvalidGraph) {
			t.Fatalf("err = %v, want ErrInvalidGraph", err)
		}
	})
}

func TestUnaryAndReductionOpsLower(t *testing.T) {
	for _, op := range []compiler.OpType{
		compiler.OpSigmoid, compiler.OpTanh, compiler.OpExp, compiler.OpLog, compiler.OpSqrt,
	} {
		g := compiler.NewGraph("unary-" + string(op))
		x := mustValue(t, g, dtype.Float32, 2, 3)
		n := mustNode(t, g, op, x)
		mustNode(t, g, compiler.OpOutput, n.Outputs[0])
		mustAssign(t, g)
		p := mustLower(t, g)
		if len(p.Kernels) != 1 || !p.Kernels[0].Kernel.Op.IsElementwiseUnary() {
			t.Fatalf("%s: kernel op = %v", op, p.Kernels[0].Kernel.Op)
		}
		if _, err := CompileWGSL(p.Kernels[0].Kernel); err != nil {
			t.Fatalf("%s WGSL: %v", op, err)
		}
		if _, err := CompileSPIRV(p.Kernels[0].Kernel); err != nil {
			t.Fatalf("%s SPIR-V: %v", op, err)
		}
	}
	for _, op := range []compiler.OpType{compiler.OpSum, compiler.OpMean} {
		g := compiler.NewGraph("reduce-" + string(op))
		x := mustValue(t, g, dtype.Float32, 3, 5)
		n := mustNode(t, g, op, x)
		mustNode(t, g, compiler.OpOutput, n.Outputs[0])
		mustAssign(t, g)
		p := mustLower(t, g)
		if len(p.Kernels) != 1 || !p.Kernels[0].Kernel.Op.IsReduction() {
			t.Fatalf("%s: kernel op = %v", op, p.Kernels[0].Kernel.Op)
		}
		if _, err := CompileWGSL(p.Kernels[0].Kernel); err != nil {
			t.Fatalf("%s WGSL: %v", op, err)
		}
		if _, err := CompileSPIRV(p.Kernels[0].Kernel); err != nil {
			t.Fatalf("%s SPIR-V: %v", op, err)
		}
	}
}
