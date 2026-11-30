package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

func parseModelProto(r *pbReader, model *ONNXModel) error {
	var seen uint64
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return err
		}
		switch field {
		case 1: // ir_version
			if err := markSeen(&seen, field, "model"); err != nil {
				return err
			}
			value, err := readSingleVarint(r, wire, "ir_version")
			if err != nil {
				return err
			}
			model.IRVersion = int64(value)
		case 2: // opset_import
			if err := r.subMessage("opset import", func(nested *pbReader) error {
				return parseOperatorSetIDProto(nested, model)
			}); err != nil {
				return err
			}
		case 7: // graph
			if err := markSeen(&seen, field, "model"); err != nil {
				return err
			}
			if err := r.subMessage("graph", func(nested *pbReader) error {
				return parseGraphProto(nested, model)
			}); err != nil {
				return err
			}
		default:
			if err := r.skip(wire); err != nil {
				return err
			}
		}
	}
	return nil
}

func readSingleVarint(r *pbReader, wire int, label string) (uint64, error) {
	if wire != pbWireVarint {
		return 0, fmt.Errorf("%w: %s must be a varint", errs.ErrInvalidSerialization, label)
	}
	return r.varint()
}

func parseOperatorSetIDProto(r *pbReader, model *ONNXModel) error {
	var domain string
	var version int64
	var seenDomain, seenVersion bool
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return err
		}
		switch field {
		case 1: // domain
			domain, err = readStringField(r, wire, r.limits.MaxStringBytes, "opset domain")
			if err != nil {
				return err
			}
			seenDomain = true
		case 2: // version
			var value uint64
			value, err = readSingleVarint(r, wire, "opset version")
			if err != nil {
				return err
			}
			version = int64(value)
			seenVersion = true
		default:
			if err := r.skip(wire); err != nil {
				return err
			}
		}
	}
	if !seenDomain || !seenVersion {
		return fmt.Errorf("%w: incomplete opset import", errs.ErrInvalidSerialization)
	}
	if err := validateONNXName(domain, r.limits.MaxStringBytes, "opset domain", true); err != nil {
		return err
	}
	if domain == onnxDefaultDomain && (version < MinONNXOpset || version > MaxONNXOpset) {
		return fmt.Errorf("%w: default opset %d is outside [%d,%d]", errs.ErrUnsupportedSerializationVersion, version, MinONNXOpset, MaxONNXOpset)
	}
	if _, duplicate := model.Opsets[domain]; duplicate {
		return fmt.Errorf("%w: duplicate opset for domain %q", errs.ErrInvalidSerialization, domain)
	}
	model.Opsets[domain] = version
	return nil
}

func parseGraphProto(r *pbReader, model *ONNXModel) error {
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return err
		}
		switch field {
		case 1: // node
			if len(model.Nodes) >= r.limits.MaxNodes {
				return resourceCountLimit("onnx_nodes", len(model.Nodes)+1, r.limits.MaxNodes)
			}
			err = r.subMessage("node", func(nested *pbReader) error {
				node, err := parseNodeProto(nested, r.limits)
				if err != nil {
					return err
				}
				model.Nodes = append(model.Nodes, node)
				return nil
			})
		case 2: // name
			model.Name, err = readStringField(r, wire, r.limits.MaxStringBytes, "graph name")
			if err == nil {
				err = validateONNXName(model.Name, r.limits.MaxStringBytes, "graph name", true)
			}
		case 5: // initializer
			if len(model.initializers) >= r.limits.MaxTensors {
				return resourceCountLimit("onnx_tensors", len(model.initializers)+1, r.limits.MaxTensors)
			}
			err = r.subMessage("initializer", func(nested *pbReader) error {
				return parseTensorProto(nested, model)
			})
		case 11: // input
			if len(model.Inputs) >= r.limits.MaxInputs {
				return resourceCountLimit("onnx_inputs", len(model.Inputs)+1, r.limits.MaxInputs)
			}
			err = r.subMessage("input", func(nested *pbReader) error {
				info, err := parseValueInfoProto(nested, r.limits)
				if err != nil {
					return err
				}
				model.Inputs = append(model.Inputs, info)
				registerValueInfo(model, info)
				return nil
			})
		case 12: // output
			if len(model.Outputs) >= r.limits.MaxOutputs {
				return resourceCountLimit("onnx_outputs", len(model.Outputs)+1, r.limits.MaxOutputs)
			}
			err = r.subMessage("output", func(nested *pbReader) error {
				info, err := parseValueInfoProto(nested, r.limits)
				if err != nil {
					return err
				}
				model.Outputs = append(model.Outputs, info)
				registerValueInfo(model, info)
				return nil
			})
		case 10: // value_info
			err = r.subMessage("value_info", func(nested *pbReader) error {
				info, err := parseValueInfoProto(nested, r.limits)
				if err != nil {
					return err
				}
				registerValueInfo(model, info)
				return nil
			})
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return err
		}
	}
	return nil
}

func parseNodeProto(r *pbReader, limits ONNXLimits) (ONNXNode, error) {
	node := ONNXNode{Attributes: make(map[string]ONNXAttribute)}
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return ONNXNode{}, err
		}
		switch field {
		case 1: // name
			node.Name, err = readStringField(r, wire, limits.MaxStringBytes, "node name")
		case 2: // input
			var value string
			value, err = readStringField(r, wire, limits.MaxStringBytes, "node input")
			if err == nil {
				if len(node.Inputs) >= limits.MaxInputs {
					err = resourceCountLimit("onnx_node_inputs", len(node.Inputs)+1, limits.MaxInputs)
				} else {
					node.Inputs = append(node.Inputs, value)
				}
			}
		case 3: // output
			var value string
			value, err = readStringField(r, wire, limits.MaxStringBytes, "node output")
			if err == nil {
				if len(node.Outputs) >= limits.MaxOutputs {
					err = resourceCountLimit("onnx_node_outputs", len(node.Outputs)+1, limits.MaxOutputs)
				} else {
					node.Outputs = append(node.Outputs, value)
				}
			}
		case 4: // domain
			node.Domain, err = readStringField(r, wire, limits.MaxStringBytes, "node domain")
		case 5: // op_type
			node.OpType, err = readStringField(r, wire, limits.MaxStringBytes, "node op_type")
		case 6: // attribute
			if len(node.Attributes) >= limits.MaxAttributes {
				err = resourceCountLimit("onnx_attributes", len(node.Attributes)+1, limits.MaxAttributes)
			} else {
				err = r.subMessage("attribute", func(nested *pbReader) error {
					attribute, err := parseAttributeProto(nested, limits)
					if err != nil {
						return err
					}
					if _, duplicate := node.Attributes[attribute.Name]; duplicate {
						return fmt.Errorf("%w: duplicate node attribute %q", errs.ErrInvalidSerialization, attribute.Name)
					}
					node.Attributes[attribute.Name] = attribute
					return nil
				})
			}
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return ONNXNode{}, err
		}
	}
	if err := validateONNXName(node.OpType, limits.MaxStringBytes, "node op_type", false); err != nil {
		return ONNXNode{}, err
	}
	if err := validateONNXName(node.Name, limits.MaxStringBytes, "node name", true); err != nil {
		return ONNXNode{}, err
	}
	if err := validateONNXName(node.Domain, limits.MaxStringBytes, "node domain", true); err != nil {
		return ONNXNode{}, err
	}
	if err := validateUniqueStrings(node.Inputs, limits.MaxStringBytes, "node input", true); err != nil {
		return ONNXNode{}, err
	}
	if err := validateUniqueStrings(node.Outputs, limits.MaxStringBytes, "node output", false); err != nil {
		return ONNXNode{}, err
	}
	return node, nil
}

func parseAttributeProto(r *pbReader, limits ONNXLimits) (ONNXAttribute, error) {
	var attribute ONNXAttribute
	for r.pos < len(r.data) {
		field, wire, err := r.tag()
		if err != nil {
			return ONNXAttribute{}, err
		}
		switch field {
		case 1: // name
			attribute.Name, err = readStringField(r, wire, limits.MaxStringBytes, "attribute name")
		case 2: // f
			attribute.Kind = ONNXAttributeFloat
			attribute.Float, err = float32FromWire(r, wire)
		case 3: // i
			attribute.Kind = ONNXAttributeInt
			var value uint64
			value, err = readSingleVarint(r, wire, "attribute int")
			attribute.Int = int64(value)
		case 4: // s
			attribute.Kind = ONNXAttributeString
			attribute.Text, err = readStringField(r, wire, limits.MaxStringBytes, "attribute string")
		case 7: // ints
			attribute.Kind = ONNXAttributeInts
			attribute.Ints, err = readPackedVarints(r, wire, newCount(limits.MaxAttributes), int64(limits.MaxAttributes))
		case 8: // floats
			attribute.Kind = ONNXAttributeFloats
			attribute.Floats, err = readPackedFloat32s(r, wire, newCount(limits.MaxAttributes), int64(limits.MaxAttributes))
		default:
			err = r.skip(wire)
		}
		if err != nil {
			return ONNXAttribute{}, err
		}
	}
	if err := validateONNXName(attribute.Name, limits.MaxStringBytes, "attribute name", false); err != nil {
		return ONNXAttribute{}, err
	}
	return attribute, nil
}

func newCount(limit int) *int {
	value := 0
	_ = limit
	return &value
}

func float32FromWire(r *pbReader, wire int) (float32, error) {
	if wire != pbWire32 {
		return 0, fmt.Errorf("%w: float attribute must be fixed32", errs.ErrInvalidSerialization)
	}
	if err := r.skipFixed(4); err != nil {
		return 0, err
	}
	return float32FromLE(r.data[r.pos-4 : r.pos]), nil
}
