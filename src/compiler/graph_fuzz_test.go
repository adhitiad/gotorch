package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func FuzzUnmarshalIR(f *testing.F) {
	g := NewGraph("fuzz-ir-seed")
	value, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		f.Fatalf("AddValue: %v", err)
	}
	if _, err := g.AddNode(OpOutput, value); err != nil {
		f.Fatalf("AddNode: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		f.Fatalf("AssignInferredOutputs: %v", err)
	}
	seed, err := g.MarshalIR()
	if err != nil {
		f.Fatalf("MarshalIR: %v", err)
	}
	f.Add(seed)
	f.Add([]byte("{}"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		decoded, err := UnmarshalIR(data)
		if err != nil {
			return
		}
		if err := decoded.Validate(); err != nil {
			t.Fatalf("decoded graph tidak valid: %v", err)
		}
	})
}

func FuzzGraphValidate(f *testing.F) {
	f.Add([]byte{0, 0, 0, 0})
	f.Add([]byte{1, 2, 1, 1, 0})
	f.Add([]byte{2, 1, 0, 255, 3})

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) == 0 || len(data) > 32 {
			return
		}
		var control [32]byte
		copy(control[:], data)

		g := NewGraph("fuzz")
		valueCount := int(control[0]%6) + 1
		values := make([]*Value, valueCount)
		for i := range values {
			dimension := int64(control[(i+1)%len(control)]%4) + 1
			v, err := g.AddValue(dtype.Float32, []int64{dimension})
			if err != nil {
				return
			}
			values[i] = v
		}

		ops := []OpType{OpPlaceholder, OpConstant, OpAdd, OpMul, OpMatMul, OpRelu, OpOutput}
		for i := 1; i <= 6; i++ {
			op := ops[int(control[i])%len(ops)]
			var inputs []*Value
			switch op {
			case OpAdd, OpMul, OpMatMul:
				inputs = []*Value{
					values[int(control[(i+1)%len(control)])%valueCount],
					values[int(control[(i+2)%len(control)])%valueCount],
				}
			case OpRelu, OpOutput:
				inputs = []*Value{values[int(control[(i+1)%len(control)])%valueCount]}
			}
			node, err := g.AddNode(op, inputs...)
			if err != nil {
				continue
			}
			flags := control[len(control)-1]
			if flags&0x01 != 0 && len(node.Inputs) > 0 {
				node.Inputs[0] = nil
			}
			if flags&0x02 != 0 && len(values) > 0 {
				values[int(control[0])%valueCount].From = node
			}
			if flags&0x04 != 0 && len(values) > 0 {
				values[int(control[0])%valueCount].From = nil
			}
		}

		_ = g.Validate()
		_ = g.ValidateWithArity()
	})
}
