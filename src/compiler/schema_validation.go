package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// validateNodeSchemaContract enforces the generic parts of an operator schema:
// allowed dtypes, input/output dtype relationships, and typed attributes.
// Operator-specific shape/rank rules remain in the schema Validate hook.
func validateNodeSchemaContract(n *Node, schema OpSchema) error {
	if n == nil {
		return fmt.Errorf("%w: nil node", errs.ErrInvalidGraph)
	}
	for i, in := range n.Inputs {
		if in == nil || in.DType == dtype.Invalid {
			continue
		}
		if !schemaAllowsDType(schema.SupportedDTypes, in.DType) {
			return fmt.Errorf("%w: node %d (%s) input %d dtype %v is not supported", errs.ErrUnsupportedDType, n.ID, n.Op, i, in.DType)
		}
	}
	for i, out := range n.Outputs {
		if out == nil || out.DType == dtype.Invalid {
			continue
		}
		if !schemaAllowsDType(schema.SupportedDTypes, out.DType) {
			return fmt.Errorf("%w: node %d (%s) output %d dtype %v is not supported", errs.ErrUnsupportedDType, n.ID, n.Op, i, out.DType)
		}
	}
	if schema.SameInputDType {
		first := dtype.Invalid
		for i, in := range n.Inputs {
			if in == nil || in.DType == dtype.Invalid {
				continue
			}
			if first == dtype.Invalid {
				first = in.DType
				continue
			}
			if in.DType != first {
				return fmt.Errorf("%w: node %d (%s) input %d dtype %v differs from input 0 dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, i, in.DType, first)
			}
		}
	}
	if schema.AliasesInput {
		if len(n.Inputs) == 0 {
			return fmt.Errorf("%w: node %d (%s) aliases input 0 but has no inputs", errs.ErrInvalidArgument, n.ID, n.Op)
		}
		for i, out := range n.Outputs {
			if out != nil && !out.AliasConstraint {
				return fmt.Errorf("%w: node %d (%s) output %d aliases input storage and must be alias-constrained", errs.ErrInvalidArgument, n.ID, n.Op, i)
			}
		}
	}
	if schema.SameOutputDTypeAs >= 0 {
		if schema.SameOutputDTypeAs >= len(n.Inputs) {
			return fmt.Errorf("%w: node %d (%s) schema output dtype source %d exceeds input count %d", errs.ErrInvalidArgument, n.ID, n.Op, schema.SameOutputDTypeAs, len(n.Inputs))
		}
		src := n.Inputs[schema.SameOutputDTypeAs]
		if src != nil && src.DType != dtype.Invalid {
			for i, out := range n.Outputs {
				if out == nil || out.DType == dtype.Invalid {
					continue
				}
				if out.DType != src.DType {
					return fmt.Errorf("%w: node %d (%s) output %d dtype %v differs from input %d dtype %v", errs.ErrInvalidArgument, n.ID, n.Op, i, out.DType, schema.SameOutputDTypeAs, src.DType)
				}
			}
		}
	}
	return validateNodeAttrs(n, schema)
}

func schemaAllowsDType(allowed []dtype.DType, dt dtype.DType) bool {
	if dt == dtype.Invalid {
		return false
	}
	if len(allowed) == 0 {
		return dt.Valid()
	}
	for _, candidate := range allowed {
		if candidate == dt {
			return true
		}
	}
	return false
}

// isCompilerAttr reports whether name is an attribute owned by the compiler.
// Such an attribute is rejected when the operator schema does not declare it.
func isCompilerAttr(name string) bool {
	switch name {
	case AttrSideEffect, AttrAxes, AttrKeepDims, AttrPerm, AttrShape, AttrAxis,
		AttrStride, AttrPadding, AttrDilation, AttrGroups, AttrEpsilon, "fused_ops", constantValueKey:
		return true
	default:
		return false
	}
}

func validateNodeAttrs(n *Node, schema OpSchema) error {
	if len(n.Attrs) == 0 {
		return nil
	}
	keys := make([]string, 0, len(n.Attrs))
	for key := range n.Attrs {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	for _, key := range keys {
		value := n.Attrs[key]
		declared, ok := schema.Attrs[key]
		if !ok {
			if isCompilerAttr(key) {
				return fmt.Errorf("%w: node %d (%s) attribute %q is not valid for this operator", errs.ErrInvalidArgument, n.ID, n.Op, key)
			}
			// Extension metadata attributes are allowed; Fingerprint rejects
			// values it cannot render deterministically.
			continue
		}
		if err := validateAttrType(key, declared, value); err != nil {
			return fmt.Errorf("%w: node %d (%s): %v", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}
	}
	return nil
}

func validateAttrType(name, declared string, value any) error {
	switch declared {
	case "bool":
		if _, ok := value.(bool); !ok {
			return fmt.Errorf("attribute %q must be bool", name)
		}
	case "string":
		if _, ok := value.(string); !ok {
			return fmt.Errorf("attribute %q must be string", name)
		}
	case "int":
		if _, ok := value.(int); !ok {
			return fmt.Errorf("attribute %q must be int", name)
		}
	case "int64":
		if _, ok := value.(int64); !ok {
			return fmt.Errorf("attribute %q must be int64", name)
		}
	case "float64":
		if _, ok := value.(float64); !ok {
			return fmt.Errorf("attribute %q must be float64", name)
		}
	case "[]OpType":
		ops, ok := value.([]OpType)
		if !ok {
			return fmt.Errorf("attribute %q must be []OpType", name)
		}
		if name == "fused_ops" {
			if len(ops) < 2 {
				return fmt.Errorf("attribute %q must list at least two ops", name)
			}
			for _, op := range ops {
				if _, registered := LookupOpSchema(op); !registered {
					return fmt.Errorf("attribute %q references unregistered op %q", name, op)
				}
			}
		}
	case "[]float64":
		if _, ok := value.([]float64); !ok {
			return fmt.Errorf("attribute %q must be []float64", name)
		}
	case "[]string":
		if _, ok := value.([]string); !ok {
			return fmt.Errorf("attribute %q must be []string", name)
		}
	case "[]int":
		if _, ok := value.([]int); !ok {
			return fmt.Errorf("attribute %q must be []int", name)
		}
	default:
		return fmt.Errorf("attribute %q declares unsupported schema type %q", name, declared)
	}
	return nil
}

// schemaAttrTypeSupported reports whether validateAttrType knows the declared type.
func schemaAttrTypeSupported(declared string) bool {
	switch declared {
	case "bool", "string", "int", "int64", "float64", "[]OpType", "[]float64", "[]string", "[]int":
		return true
	default:
		return false
	}
}
