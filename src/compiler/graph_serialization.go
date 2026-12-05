package compiler

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strconv"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Format serialisasi Graph IR versi saat ini. Desain lengkap: ADR-0017.
const serializedGraphFormat = "gotorch-graph-ir"

// Batas keras input serialisasi. Nilai ini ditegakkan pada encode dan decode
// karena payload serialisasi adalah input tidak tepercaya saat decode.
const (
	// MaxSerializedGraphBytes adalah ukuran maksimum satu dokumen IR.
	MaxSerializedGraphBytes = 64 << 20
	// MaxSerializedGraphNodes adalah jumlah node maksimum dalam satu graph.
	MaxSerializedGraphNodes = 250000
	// MaxSerializedGraphValues adalah jumlah value maksimum dalam satu graph.
	MaxSerializedGraphValues = 500000
	// MaxSerializedGraphConstants adalah total elemen konstanta maksimum.
	MaxSerializedGraphConstants = 4000000
	// MaxSerializedGraphNameBytes adalah panjang nama graph maksimum.
	MaxSerializedGraphNameBytes = 1024
	// MaxSerializedShapeRank adalah rank shape maksimum yang diterima.
	MaxSerializedShapeRank = 32
	// MaxSerializedAttrsPerNode adalah jumlah atribut maksimum per node.
	MaxSerializedAttrsPerNode = 64
	// MaxSerializedAttrStringBytes adalah panjang string atribut maksimum.
	MaxSerializedAttrStringBytes = 4096
)

type serializedEnvelope struct {
	Format  string          `json:"format"`
	Version int             `json:"version"`
	SHA256  string          `json:"sha256"`
	Payload json.RawMessage `json:"payload"`
}

type serializedPayload struct {
	Name        string               `json:"name"`
	NextNodeID  int64                `json:"next_node_id"`
	NextValueID int64                `json:"next_value_id"`
	Values      []serializedValue    `json:"values"`
	Nodes       []serializedNode     `json:"nodes"`
	Constants   []serializedConstant `json:"constants"`
}

type serializedValue struct {
	ID         int64   `json:"id"`
	DType      string  `json:"dtype"`
	Shape      []int64 `json:"shape"`
	Layout     string  `json:"layout"`
	DeviceKind string  `json:"device_kind"`
	DeviceID   string  `json:"device_id"`
	Alias      bool    `json:"alias"`
	Parameter  bool    `json:"parameter"`
	Mutable    bool    `json:"mutable"`
}

type serializedNode struct {
	ID      int64            `json:"id"`
	Op      string           `json:"op"`
	Inputs  []int64          `json:"inputs"`
	Outputs []int64          `json:"outputs"`
	Attrs   []serializedAttr `json:"attrs"`
}

// serializedAttr adalah representasi bertag satu atribut node. Tepat satu
// field nilai terisi sesuai Type; tipe lain ditolak pada decode.
type serializedAttr struct {
	Name    string   `json:"name"`
	Type    string   `json:"type"`
	Bool    *bool    `json:"bool,omitempty"`
	Str     *string  `json:"str,omitempty"`
	Int     *int64   `json:"int,omitempty"`
	Float   *string  `json:"float,omitempty"`
	Ops     []string `json:"ops,omitempty"`
	Floats  []string `json:"floats,omitempty"`
	Strings []string `json:"strings,omitempty"`
	Ints    []int64  `json:"ints,omitempty"`
}

type serializedConstant struct {
	ValueID int64    `json:"value_id"`
	Values  []string `json:"values"`
}

// MarshalIR mengkodekan graph ke format serialisasi v1 yang deterministik.
// Graph yang tidak valid ditolak sebelum encoding apa pun dilakukan.
func (g *Graph) MarshalIR() ([]byte, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	payload, err := g.toSerializedPayload()
	if err != nil {
		return nil, err
	}
	payloadBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(payloadBytes)
	envelope := serializedEnvelope{
		Format:  serializedGraphFormat,
		Version: IRVersion,
		SHA256:  hex.EncodeToString(sum[:]),
		Payload: payloadBytes,
	}
	out, err := json.Marshal(envelope)
	if err != nil {
		return nil, err
	}
	if len(out) > MaxSerializedGraphBytes {
		return nil, fmt.Errorf("%w: serialized graph is %d bytes, limit %d", errs.ErrInvalidArgument, len(out), MaxSerializedGraphBytes)
	}
	return out, nil
}

// WriteIR menulis graph dalam format serialisasi v1 ke w.
func (g *Graph) WriteIR(w io.Writer) error {
	if w == nil {
		return fmt.Errorf("%w: nil writer", errs.ErrInvalidArgument)
	}
	data, err := g.MarshalIR()
	if err != nil {
		return err
	}
	_, err = w.Write(data)
	return err
}

func (g *Graph) toSerializedPayload() (serializedPayload, error) {
	payload := serializedPayload{
		Name:        g.name,
		NextNodeID:  int64(g.nextNodeID),
		NextValueID: int64(g.nextValueID),
	}
	if len(g.name) > MaxSerializedGraphNameBytes {
		return payload, fmt.Errorf("%w: graph name exceeds %d bytes", errs.ErrInvalidArgument, MaxSerializedGraphNameBytes)
	}
	if len(g.nodes) > MaxSerializedGraphNodes {
		return payload, fmt.Errorf("%w: graph has %d nodes, limit %d", errs.ErrInvalidArgument, len(g.nodes), MaxSerializedGraphNodes)
	}
	if len(g.values) > MaxSerializedGraphValues {
		return payload, fmt.Errorf("%w: graph has %d values, limit %d", errs.ErrInvalidArgument, len(g.values), MaxSerializedGraphValues)
	}
	for _, v := range g.Values() {
		if v == nil {
			return payload, fmt.Errorf("%w: graph contains a nil value", errs.ErrInvalidGraph)
		}
		if len(v.Shape) > MaxSerializedShapeRank {
			return payload, fmt.Errorf("%w: value %d shape rank %d exceeds %d", errs.ErrInvalidArgument, v.ID, len(v.Shape), MaxSerializedShapeRank)
		}
		layout := "invalid"
		if v.Layout.Valid() {
			layout = v.Layout.String()
		}
		payload.Values = append(payload.Values, serializedValue{
			ID:         int64(v.ID),
			DType:      v.DType.String(),
			Shape:      copyShapePreservingNil(v.Shape),
			Layout:     layout,
			DeviceKind: v.Device.Kind.String(),
			DeviceID:   v.Device.ID,
			Alias:      v.AliasConstraint,
			Parameter:  g.parameterValues[v.ID],
			Mutable:    g.mutableValues[v.ID],
		})
	}
	for _, n := range g.Nodes() {
		if n == nil {
			return payload, fmt.Errorf("%w: graph contains a nil node", errs.ErrInvalidGraph)
		}
		if len(n.Attrs) > MaxSerializedAttrsPerNode {
			return payload, fmt.Errorf("%w: node %d has %d attrs, limit %d", errs.ErrInvalidArgument, n.ID, len(n.Attrs), MaxSerializedAttrsPerNode)
		}
		node := serializedNode{
			ID:      int64(n.ID),
			Op:      string(n.Op),
			Inputs:  valueIDsAsInt64(n.Inputs),
			Outputs: valueIDsAsInt64(n.Outputs),
		}
		names := make([]string, 0, len(n.Attrs))
		for name := range n.Attrs {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			if name == constantValueKey {
				// Atribut turunan: sumber kanonisnya adalah tabel
				// konstanta, bukan atribut node.
				continue
			}
			if len(name) > MaxSerializedAttrStringBytes {
				return payload, fmt.Errorf("%w: node %d attr name exceeds %d bytes", errs.ErrInvalidArgument, n.ID, MaxSerializedAttrStringBytes)
			}
			attr, err := encodeSerializedAttr(n.ID, n.Op, name, n.Attrs[name])
			if err != nil {
				return payload, err
			}
			node.Attrs = append(node.Attrs, attr)
		}
		payload.Nodes = append(payload.Nodes, node)
	}
	totalConstants := 0
	for _, id := range g.SortedValueIDs() {
		data, ok := g.constantValues[id]
		if !ok {
			continue
		}
		totalConstants += len(data)
		if totalConstants > MaxSerializedGraphConstants {
			return payload, fmt.Errorf("%w: graph constants exceed %d elements", errs.ErrInvalidArgument, MaxSerializedGraphConstants)
		}
		values := make([]string, len(data))
		for i, f := range data {
			values[i] = formatSerializedFloat(f)
		}
		payload.Constants = append(payload.Constants, serializedConstant{ValueID: int64(id), Values: values})
	}
	return payload, nil
}

func valueIDsAsInt64(values []*Value) []int64 {
	ids := make([]int64, 0, len(values))
	for _, v := range values {
		if v != nil {
			ids = append(ids, int64(v.ID))
		}
	}
	return ids
}

func formatSerializedFloat(f float64) string {
	return strconv.FormatFloat(f, 'g', -1, 64)
}

func parseSerializedFloat(s string) (float64, error) {
	return strconv.ParseFloat(s, 64)
}

func encodeSerializedAttr(nodeID NodeID, op OpType, name string, value any) (serializedAttr, error) {
	attr := serializedAttr{Name: name}
	switch v := value.(type) {
	case bool:
		attr.Type = "bool"
		attr.Bool = &v
	case string:
		if len(v) > MaxSerializedAttrStringBytes {
			return attr, fmt.Errorf("%w: node %d attr %q exceeds %d bytes", errs.ErrInvalidArgument, nodeID, name, MaxSerializedAttrStringBytes)
		}
		attr.Type = "string"
		attr.Str = &v
	case int:
		attr.Type = "int"
		iv := int64(v)
		attr.Int = &iv
	case int64:
		attr.Type = "int64"
		attr.Int = &v
	case float32:
		attr.Type = "float32"
		s := strconv.FormatFloat(float64(v), 'g', -1, 32)
		attr.Float = &s
	case float64:
		attr.Type = "float64"
		s := formatSerializedFloat(v)
		attr.Float = &s
	case []OpType:
		attr.Type = "ops"
		for _, o := range v {
			attr.Ops = append(attr.Ops, string(o))
		}
	case []float64:
		attr.Type = "floats"
		for _, f := range v {
			attr.Floats = append(attr.Floats, formatSerializedFloat(f))
		}
	case []string:
		attr.Type = "strings"
		for _, s := range v {
			if len(s) > MaxSerializedAttrStringBytes {
				return attr, fmt.Errorf("%w: node %d attr %q element exceeds %d bytes", errs.ErrInvalidArgument, nodeID, name, MaxSerializedAttrStringBytes)
			}
			attr.Strings = append(attr.Strings, s)
		}
	case []int:
		attr.Type = "ints"
		for _, iv := range v {
			attr.Ints = append(attr.Ints, int64(iv))
		}
	default:
		return attr, fmt.Errorf("%w: node %d (%s) attr %q has unsupported serialized type %T", errs.ErrInvalidArgument, nodeID, op, name, value)
	}
	return attr, nil
}

func parseSerializedDType(s string) (dtype.DType, error) {
	if s == dtype.Invalid.String() {
		return dtype.Invalid, nil
	}
	for dt := dtype.Bool; dt <= dtype.Complex128; dt++ {
		if dt.String() == s {
			return dt, nil
		}
	}
	return dtype.Invalid, fmt.Errorf("%w: unknown dtype %q", errs.ErrInvalidArgument, s)
}

func parseSerializedLayout(s string) (tensor.Layout, error) {
	switch s {
	case tensor.LayoutInvalid.String():
		return tensor.LayoutInvalid, nil
	case tensor.LayoutContiguous.String():
		return tensor.LayoutContiguous, nil
	case tensor.LayoutStrided.String():
		return tensor.LayoutStrided, nil
	default:
		return tensor.LayoutInvalid, fmt.Errorf("%w: unknown layout %q", errs.ErrInvalidLayout, s)
	}
}

func parseSerializedDeviceKind(s string) (accelerator.DeviceKind, error) {
	switch s {
	case accelerator.DeviceKindInvalid.String():
		return accelerator.DeviceKindInvalid, nil
	case accelerator.DeviceKindCPU.String():
		return accelerator.DeviceKindCPU, nil
	case accelerator.DeviceKindGPU.String():
		return accelerator.DeviceKindGPU, nil
	case accelerator.DeviceKindTPU.String():
		return accelerator.DeviceKindTPU, nil
	case accelerator.DeviceKindNPU.String():
		return accelerator.DeviceKindNPU, nil
	default:
		return accelerator.DeviceKindInvalid, fmt.Errorf("%w: unknown device kind %q", errs.ErrInvalidArgument, s)
	}
}
