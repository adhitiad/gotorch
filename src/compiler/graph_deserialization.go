package compiler

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// UnmarshalIR mendekode satu dokumen Graph IR versi saat ini. Input
// diperlakukan sebagai tidak tepercaya: ukuran dibatasi, digest payload
// diverifikasi sebelum interpretasi, field tak dikenal ditolak, dan graph
// hasil rekonstruksi divalidasi penuh sebelum dikembalikan.
func UnmarshalIR(data []byte) (*Graph, error) {
	if len(data) > MaxSerializedGraphBytes {
		return nil, fmt.Errorf("%w: serialized graph is %d bytes, limit %d", errs.ErrInvalidArgument, len(data), MaxSerializedGraphBytes)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var envelope serializedEnvelope
	if err := dec.Decode(&envelope); err != nil {
		return nil, fmt.Errorf("%w: decode graph IR envelope: %v", errs.ErrInvalidArgument, err)
	}
	if err := ensureJSONEOF(dec); err != nil {
		return nil, err
	}
	if envelope.Format != serializedGraphFormat {
		return nil, fmt.Errorf("%w: unknown serialized graph format %.64q", errs.ErrInvalidArgument, envelope.Format)
	}
	if envelope.Version != IRVersion {
		return nil, fmt.Errorf("%w: serialized graph IR version %d, supported version is %d", errs.ErrUnsupportedSerializationVersion, envelope.Version, IRVersion)
	}
	sum := sha256.Sum256(envelope.Payload)
	if !strings.EqualFold(hex.EncodeToString(sum[:]), envelope.SHA256) {
		return nil, fmt.Errorf("%w: serialized graph payload checksum mismatch", errs.ErrInvalidArgument)
	}
	return parseSerializedPayload(envelope.Payload)
}

// ReadIR membaca satu dokumen Graph IR dari r dengan batas ukuran yang sama
// dengan UnmarshalIR.
func ReadIR(r io.Reader) (*Graph, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil reader", errs.ErrInvalidArgument)
	}
	data, err := io.ReadAll(io.LimitReader(r, MaxSerializedGraphBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > MaxSerializedGraphBytes {
		return nil, fmt.Errorf("%w: serialized graph exceeds %d bytes", errs.ErrInvalidArgument, MaxSerializedGraphBytes)
	}
	return UnmarshalIR(data)
}

func ensureJSONEOF(dec *json.Decoder) error {
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return fmt.Errorf("%w: trailing data after serialized graph", errs.ErrInvalidArgument)
		}
		return fmt.Errorf("%w: trailing data after serialized graph: %v", errs.ErrInvalidArgument, err)
	}
	return nil
}

func parseSerializedPayload(payload []byte) (*Graph, error) {
	dec := json.NewDecoder(bytes.NewReader(payload))
	dec.DisallowUnknownFields()
	var dto serializedPayload
	if err := dec.Decode(&dto); err != nil {
		return nil, fmt.Errorf("%w: decode graph IR payload: %v", errs.ErrInvalidArgument, err)
	}
	if err := ensureJSONEOF(dec); err != nil {
		return nil, err
	}
	if len(dto.Name) > MaxSerializedGraphNameBytes {
		return nil, fmt.Errorf("%w: graph name exceeds %d bytes", errs.ErrInvalidArgument, MaxSerializedGraphNameBytes)
	}
	if len(dto.Nodes) > MaxSerializedGraphNodes {
		return nil, fmt.Errorf("%w: graph has %d nodes, limit %d", errs.ErrInvalidArgument, len(dto.Nodes), MaxSerializedGraphNodes)
	}
	if len(dto.Values) > MaxSerializedGraphValues {
		return nil, fmt.Errorf("%w: graph has %d values, limit %d", errs.ErrInvalidArgument, len(dto.Values), MaxSerializedGraphValues)
	}

	values := make(map[ValueID]*Value, len(dto.Values))
	valueOrder := make([]ValueID, 0, len(dto.Values))
	var maxValueID int64
	for _, sv := range dto.Values {
		if sv.ID < 1 {
			return nil, fmt.Errorf("%w: value id %d must be positive", errs.ErrInvalidArgument, sv.ID)
		}
		id := ValueID(sv.ID)
		if _, dup := values[id]; dup {
			return nil, fmt.Errorf("%w: duplicate value id %d", errs.ErrInvalidGraph, sv.ID)
		}
		if len(sv.Shape) > MaxSerializedShapeRank {
			return nil, fmt.Errorf("%w: value %d shape rank %d exceeds %d", errs.ErrInvalidArgument, sv.ID, len(sv.Shape), MaxSerializedShapeRank)
		}
		dt, err := parseSerializedDType(sv.DType)
		if err != nil {
			return nil, err
		}
		layout, err := parseSerializedLayout(sv.Layout)
		if err != nil {
			return nil, err
		}
		kind, err := parseSerializedDeviceKind(sv.DeviceKind)
		if err != nil {
			return nil, err
		}
		device := accelerator.Device{Kind: kind, ID: sv.DeviceID}
		if sv.DeviceID != "" {
			if err := device.Validate(); err != nil {
				return nil, err
			}
		}
		values[id] = &Value{
			ID:              id,
			DType:           dt,
			Shape:           sv.Shape,
			Layout:          layout,
			Device:          device,
			AliasConstraint: sv.Alias,
		}
		valueOrder = append(valueOrder, id)
		if sv.ID > maxValueID {
			maxValueID = sv.ID
		}
	}
	if dto.NextValueID < 1 || dto.NextValueID <= maxValueID {
		return nil, fmt.Errorf("%w: next_value_id %d must exceed max value id %d", errs.ErrInvalidArgument, dto.NextValueID, maxValueID)
	}

	nodes := make(map[NodeID]*Node, len(dto.Nodes))
	nodeOrder := make([]NodeID, 0, len(dto.Nodes))
	var maxNodeID int64
	for _, sn := range dto.Nodes {
		if sn.ID < 1 {
			return nil, fmt.Errorf("%w: node id %d must be positive", errs.ErrInvalidArgument, sn.ID)
		}
		id := NodeID(sn.ID)
		if _, dup := nodes[id]; dup {
			return nil, fmt.Errorf("%w: duplicate node id %d", errs.ErrInvalidGraph, sn.ID)
		}
		if len(sn.Attrs) > MaxSerializedAttrsPerNode {
			return nil, fmt.Errorf("%w: node %d has %d attrs, limit %d", errs.ErrInvalidArgument, sn.ID, len(sn.Attrs), MaxSerializedAttrsPerNode)
		}
		node := &Node{ID: id, Op: OpType(sn.Op), Attrs: make(map[string]any, len(sn.Attrs))}
		for _, inID := range sn.Inputs {
			in, ok := values[ValueID(inID)]
			if !ok {
				return nil, fmt.Errorf("%w: node %d references unknown input value %d", errs.ErrInvalidArgument, sn.ID, inID)
			}
			node.Inputs = append(node.Inputs, in)
		}
		for _, outID := range sn.Outputs {
			out, ok := values[ValueID(outID)]
			if !ok {
				return nil, fmt.Errorf("%w: node %d references unknown output value %d", errs.ErrInvalidArgument, sn.ID, outID)
			}
			if out.From != nil {
				return nil, fmt.Errorf("%w: value %d produced by multiple nodes", errs.ErrInvalidGraph, outID)
			}
			out.From = node
			node.Outputs = append(node.Outputs, out)
		}
		for _, sa := range sn.Attrs {
			value, err := decodeSerializedAttr(sa)
			if err != nil {
				return nil, err
			}
			if _, dup := node.Attrs[sa.Name]; dup {
				return nil, fmt.Errorf("%w: node %d duplicate attr %q", errs.ErrInvalidGraph, sn.ID, sa.Name)
			}
			node.Attrs[sa.Name] = value
		}
		nodes[id] = node
		nodeOrder = append(nodeOrder, id)
		if sn.ID > maxNodeID {
			maxNodeID = sn.ID
		}
	}
	if dto.NextNodeID < 1 || dto.NextNodeID <= maxNodeID {
		return nil, fmt.Errorf("%w: next_node_id %d must exceed max node id %d", errs.ErrInvalidArgument, dto.NextNodeID, maxNodeID)
	}

	g := &Graph{
		graphID:     newGraphID(),
		irVersion:   IRVersion,
		name:        dto.Name,
		nodes:       nodes,
		values:      values,
		nodeOrder:   nodeOrder,
		valueOrder:  valueOrder,
		nextNodeID:  NodeID(dto.NextNodeID),
		nextValueID: ValueID(dto.NextValueID),
	}
	for _, sv := range dto.Values {
		id := ValueID(sv.ID)
		if sv.Parameter {
			if g.parameterValues == nil {
				g.parameterValues = make(map[ValueID]bool)
			}
			g.parameterValues[id] = true
		}
		if sv.Mutable {
			if g.mutableValues == nil {
				g.mutableValues = make(map[ValueID]bool)
			}
			g.mutableValues[id] = true
		}
	}
	totalConstants := 0
	seenConstants := make(map[ValueID]bool, len(dto.Constants))
	for _, sc := range dto.Constants {
		id := ValueID(sc.ValueID)
		v, ok := values[id]
		if !ok {
			return nil, fmt.Errorf("%w: constant references unknown value %d", errs.ErrInvalidArgument, sc.ValueID)
		}
		if seenConstants[id] {
			return nil, fmt.Errorf("%w: duplicate constant for value %d", errs.ErrInvalidGraph, sc.ValueID)
		}
		seenConstants[id] = true
		totalConstants += len(sc.Values)
		if totalConstants > MaxSerializedGraphConstants {
			return nil, fmt.Errorf("%w: graph constants exceed %d elements", errs.ErrInvalidArgument, MaxSerializedGraphConstants)
		}
		vals := make([]float64, len(sc.Values))
		for i, s := range sc.Values {
			f, err := parseSerializedFloat(s)
			if err != nil {
				return nil, fmt.Errorf("%w: constant value %d element %d: %v", errs.ErrInvalidArgument, sc.ValueID, i, err)
			}
			vals[i] = f
		}
		if err := g.SetConstantValue(id, vals); err != nil {
			return nil, err
		}
		if v.From != nil && v.From.Op == OpConstant {
			v.From.Attrs[constantValueKey] = append([]float64(nil), vals...)
		}
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	return g, nil
}

func decodeSerializedAttr(a serializedAttr) (any, error) {
	if a.Name == "" || len(a.Name) > MaxSerializedAttrStringBytes {
		return nil, fmt.Errorf("%w: attr name length %d exceeds %d", errs.ErrInvalidArgument, len(a.Name), MaxSerializedAttrStringBytes)
	}
	set := 0
	if a.Bool != nil {
		set++
	}
	if a.Str != nil {
		set++
	}
	if a.Int != nil {
		set++
	}
	if a.Float != nil {
		set++
	}
	if a.Ops != nil {
		set++
	}
	if a.Floats != nil {
		set++
	}
	if a.Strings != nil {
		set++
	}
	if a.Ints != nil {
		set++
	}
	if set != 1 {
		return nil, fmt.Errorf("%w: attr %q must set exactly one typed value", errs.ErrInvalidArgument, a.Name)
	}
	switch a.Type {
	case "bool":
		if a.Bool == nil {
			return nil, fmt.Errorf("%w: attr %q type bool requires a bool value", errs.ErrInvalidArgument, a.Name)
		}
		return *a.Bool, nil
	case "string":
		if a.Str == nil {
			return nil, fmt.Errorf("%w: attr %q type string requires a string value", errs.ErrInvalidArgument, a.Name)
		}
		if len(*a.Str) > MaxSerializedAttrStringBytes {
			return nil, fmt.Errorf("%w: attr %q exceeds %d bytes", errs.ErrInvalidArgument, a.Name, MaxSerializedAttrStringBytes)
		}
		return *a.Str, nil
	case "int":
		if a.Int == nil {
			return nil, fmt.Errorf("%w: attr %q type int requires an int value", errs.ErrInvalidArgument, a.Name)
		}
		return int(*a.Int), nil
	case "int64":
		if a.Int == nil {
			return nil, fmt.Errorf("%w: attr %q type int64 requires an int value", errs.ErrInvalidArgument, a.Name)
		}
		return *a.Int, nil
	case "float32":
		if a.Float == nil {
			return nil, fmt.Errorf("%w: attr %q type float32 requires a float value", errs.ErrInvalidArgument, a.Name)
		}
		f, err := parseSerializedFloat(*a.Float)
		if err != nil {
			return nil, fmt.Errorf("%w: attr %q: %v", errs.ErrInvalidArgument, a.Name, err)
		}
		return float32(f), nil
	case "float64":
		if a.Float == nil {
			return nil, fmt.Errorf("%w: attr %q type float64 requires a float value", errs.ErrInvalidArgument, a.Name)
		}
		f, err := parseSerializedFloat(*a.Float)
		if err != nil {
			return nil, fmt.Errorf("%w: attr %q: %v", errs.ErrInvalidArgument, a.Name, err)
		}
		return f, nil
	case "ops":
		ops := make([]OpType, 0, len(a.Ops))
		for _, s := range a.Ops {
			ops = append(ops, OpType(s))
		}
		return ops, nil
	case "floats":
		vals := make([]float64, 0, len(a.Floats))
		for _, s := range a.Floats {
			f, err := parseSerializedFloat(s)
			if err != nil {
				return nil, fmt.Errorf("%w: attr %q: %v", errs.ErrInvalidArgument, a.Name, err)
			}
			vals = append(vals, f)
		}
		return vals, nil
	case "strings":
		for _, s := range a.Strings {
			if len(s) > MaxSerializedAttrStringBytes {
				return nil, fmt.Errorf("%w: attr %q element exceeds %d bytes", errs.ErrInvalidArgument, a.Name, MaxSerializedAttrStringBytes)
			}
		}
		return append([]string(nil), a.Strings...), nil
	case "ints":
		vals := make([]int, 0, len(a.Ints))
		for _, iv := range a.Ints {
			vals = append(vals, int(iv))
		}
		return vals, nil
	default:
		return nil, fmt.Errorf("%w: attr %q has unknown serialized type %q", errs.ErrInvalidArgument, a.Name, a.Type)
	}
}
