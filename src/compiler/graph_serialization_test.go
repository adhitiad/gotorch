package compiler

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func buildRichGraph(t *testing.T) (*Graph, *Node, *Node) {
	t.Helper()
	g := NewGraph("serialized-rich")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(a.ID, []float64{1, 2, 3, 4}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	if err := g.MarkParameter(a.ID, true); err != nil {
		t.Fatalf("MarkParameter: %v", err)
	}
	if err := g.MarkMutableState(b.ID, true); err != nil {
		t.Fatalf("MarkMutableState: %v", err)
	}
	if err := g.SetAliasConstraint(b.ID, true); err != nil {
		t.Fatalf("SetAliasConstraint: %v", err)
	}
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	relu.Attrs["name"] = "head"
	relu.Attrs["scale"] = int(3)
	relu.Attrs["gain"] = float64(1.5)
	relu.Attrs["tags"] = []string{"x", "y"}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g, add, relu
}

func TestSerializedGraphRoundTrip(t *testing.T) {
	g, add, relu := buildRichGraph(t)
	wantFP, err := g.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint: %v", err)
	}
	aID := g.Values()[0].ID
	bID := g.Values()[1].ID
	data, err := g.MarshalIR()
	if err != nil {
		t.Fatalf("MarshalIR: %v", err)
	}
	decoded, err := UnmarshalIR(data)
	if err != nil {
		t.Fatalf("UnmarshalIR: %v", err)
	}
	gotFP, err := decoded.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint decoded: %v", err)
	}
	if gotFP != wantFP {
		t.Fatalf("fingerprint changed across round-trip: %s -> %s", wantFP, gotFP)
	}
	if decoded.GraphID() == g.GraphID() {
		t.Fatal("decoded graph must receive a fresh GraphID")
	}
	decodedAdd, ok := decoded.Node(add.ID)
	if !ok || decodedAdd.Op != OpAdd {
		t.Fatalf("decoded add node missing: ok=%v", ok)
	}
	decodedRelu, ok := decoded.Node(relu.ID)
	if !ok {
		t.Fatal("decoded relu node missing")
	}
	if decodedRelu.Attrs["name"] != "head" {
		t.Fatalf("attr name = %v, want head", decodedRelu.Attrs["name"])
	}
	if v, isInt := decodedRelu.Attrs["scale"].(int); !isInt || v != 3 {
		t.Fatalf("attr scale = %T %v, want int 3", decodedRelu.Attrs["scale"], decodedRelu.Attrs["scale"])
	}
	if v, isFloat := decodedRelu.Attrs["gain"].(float64); !isFloat || v != 1.5 {
		t.Fatalf("attr gain = %T %v, want float64 1.5", decodedRelu.Attrs["gain"], decodedRelu.Attrs["gain"])
	}
	if !decoded.IsParameter(aID) {
		t.Fatal("parameter mark lost in round-trip")
	}
	if !decoded.IsMutableState(bID) {
		t.Fatal("mutable mark lost in round-trip")
	}
	if bv, ok := decoded.Value(bID); !ok || !bv.AliasConstraint {
		t.Fatal("alias constraint lost in round-trip")
	}
	constants, ok := decoded.GetConstantValue(aID)
	if !ok || len(constants) != 4 || constants[2] != 3 {
		t.Fatalf("constants = %v ok=%v, want [1 2 3 4]", constants, ok)
	}
	// Next IDs preserved: appending after decode continues the sequence.
	nextValue, err := decoded.AddValue(dtype.Float32, []int64{1})
	if err != nil {
		t.Fatalf("AddValue after decode: %v", err)
	}
	if nextValue.ID != g.nextValueID {
		t.Fatalf("decoded next value id = %d, want %d", nextValue.ID, g.nextValueID)
	}
	// Deterministic re-encode: byte-identical.
	again, err := decoded.MarshalIR()
	if err != nil {
		t.Fatalf("re-MarshalIR: %v", err)
	}
	// Remove the probe value effect by comparing against a fresh decode.
	fresh, err := UnmarshalIR(data)
	if err != nil {
		t.Fatalf("UnmarshalIR fresh: %v", err)
	}
	againFresh, err := fresh.MarshalIR()
	if err != nil {
		t.Fatalf("re-MarshalIR fresh: %v", err)
	}
	if string(againFresh) != string(data) {
		t.Fatal("decode-then-encode is not byte-identical")
	}
	_ = again
}

func TestSerializedGraphRoundTripUninferred(t *testing.T) {
	g := NewGraph("serialized-uninferred")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	data, err := g.MarshalIR()
	if err != nil {
		t.Fatalf("MarshalIR uninferred: %v", err)
	}
	decoded, err := UnmarshalIR(data)
	if err != nil {
		t.Fatalf("UnmarshalIR uninferred: %v", err)
	}
	dn, ok := decoded.Node(n.ID)
	if !ok {
		t.Fatal("decoded node missing")
	}
	if dn.Outputs[0].DType != dtype.Invalid || dn.Outputs[0].Shape != nil {
		t.Fatalf("uninferred output not preserved: dtype=%v shape=%v", dn.Outputs[0].DType, dn.Outputs[0].Shape)
	}
}

func TestSerializedGraphRoundTripInfNaNConstants(t *testing.T) {
	g := NewGraph("serialized-inf-const")
	v, _ := g.AddValue(dtype.Float64, []int64{3})
	if err := g.SetConstantValue(v.ID, []float64{math.Inf(1), math.Inf(-1), math.NaN()}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}
	data, err := g.MarshalIR()
	if err != nil {
		t.Fatalf("MarshalIR Inf/NaN constants: %v", err)
	}
	decoded, err := UnmarshalIR(data)
	if err != nil {
		t.Fatalf("UnmarshalIR Inf/NaN constants: %v", err)
	}
	vals, ok := decoded.GetConstantValue(v.ID)
	if !ok || len(vals) != 3 {
		t.Fatalf("constants = %v ok=%v", vals, ok)
	}
	if !math.IsInf(vals[0], 1) || !math.IsInf(vals[1], -1) || !math.IsNaN(vals[2]) {
		t.Fatalf("Inf/NaN constants not preserved: %v", vals)
	}
}

func rewrapEnvelope(t *testing.T, data []byte, mutate func(*serializedEnvelope)) []byte {
	t.Helper()
	var env serializedEnvelope
	if err := json.Unmarshal(data, &env); err != nil {
		t.Fatalf("decode test envelope: %v", err)
	}
	mutate(&env)
	out, err := json.Marshal(env)
	if err != nil {
		t.Fatalf("encode test envelope: %v", err)
	}
	return out
}

func rehashPayload(t *testing.T, env *serializedEnvelope, mutate func(map[string]any)) {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(env.Payload, &m); err != nil {
		t.Fatalf("decode test payload: %v", err)
	}
	mutate(m)
	payload, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("encode test payload: %v", err)
	}
	sum := sha256.Sum256(payload)
	env.Payload = payload
	env.SHA256 = hex.EncodeToString(sum[:])
}

func TestSerializedGraphRejectsTampering(t *testing.T) {
	g, _, _ := buildRichGraph(t)
	data, err := g.MarshalIR()
	if err != nil {
		t.Fatalf("MarshalIR: %v", err)
	}

	t.Run("checksum_mismatch", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			env.Payload = []byte(strings.Replace(string(env.Payload), "1.5", "9.9", 1))
		})
		if _, err := UnmarshalIR(tampered); err == nil {
			t.Fatal("tampered payload should fail checksum verification")
		}
	})
	t.Run("version_mismatch", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			env.Version = IRVersion + 1
		})
		if _, err := UnmarshalIR(tampered); !errors.Is(err, errs.ErrUnsupportedSerializationVersion) {
			t.Fatalf("version error = %v, want ErrUnsupportedSerializationVersion", err)
		}
	})
	t.Run("unknown_format", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			env.Format = "other-format"
		})
		if _, err := UnmarshalIR(tampered); err == nil {
			t.Fatal("unknown format should be rejected")
		}
	})
	t.Run("unknown_payload_field", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			rehashPayload(t, env, func(m map[string]any) { m["extra"] = float64(1) })
		})
		if _, err := UnmarshalIR(tampered); err == nil {
			t.Fatal("unknown payload field should be rejected")
		}
	})
	t.Run("negative_dimension", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			rehashPayload(t, env, func(m map[string]any) {
				values := m["values"].([]any)
				values[0].(map[string]any)["shape"] = []any{float64(-1), float64(2)}
			})
		})
		if _, err := UnmarshalIR(tampered); err == nil {
			t.Fatal("negative dimension should be rejected")
		}
	})
	t.Run("duplicate_value_id", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			rehashPayload(t, env, func(m map[string]any) {
				values := m["values"].([]any)
				m["values"] = append(values, values[0])
			})
		})
		if _, err := UnmarshalIR(tampered); err == nil {
			t.Fatal("duplicate value id should be rejected")
		}
	})
	t.Run("overlong_name", func(t *testing.T) {
		tampered := rewrapEnvelope(t, data, func(env *serializedEnvelope) {
			rehashPayload(t, env, func(m map[string]any) {
				m["name"] = strings.Repeat("x", MaxSerializedGraphNameBytes+1)
			})
		})
		if _, err := UnmarshalIR(tampered); err == nil {
			t.Fatal("overlong graph name should be rejected")
		}
	})
	t.Run("truncated", func(t *testing.T) {
		if _, err := UnmarshalIR(data[:len(data)/2]); err == nil {
			t.Fatal("truncated input should be rejected")
		}
	})
}

func TestMarshalIRRejectsUnsupportedAttrAndInvalidGraph(t *testing.T) {
	g, _, relu := buildRichGraph(t)
	relu.Attrs["unsupported"] = map[string]int{"x": 1}
	if _, err := g.MarshalIR(); err == nil {
		t.Fatal("unsupported attr type should fail marshal")
	}

	g2, _, _ := buildRichGraph(t)
	g2.Values()[0].Layout = tensor.LayoutStrided
	if _, err := g2.MarshalIR(); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("strided layout marshal error = %v, want ErrInvalidLayout", err)
	}
}
