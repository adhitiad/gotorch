package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func sanitizeShName(ssa string) string {
	var sb strings.Builder
	for _, r := range ssa {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' {
			sb.WriteRune(r)
		} else {
			sb.WriteByte('_')
		}
	}
	if sb.Len() == 0 {
		return "v"
	}
	return sb.String()
}

func (c *shConverter) valName(scope *shScope, ssa string) string {
	if scope != nil && scope.alias != nil {
		if aliased, ok := scope.alias[ssa]; ok {
			return aliased
		}
	}
	base := sanitizeShName(ssa)
	if scope != nil && scope.suffix != "" {
		base += "__" + scope.suffix
	}
	if aliased, ok := c.valueAlias[base]; ok {
		return aliased
	}
	return base
}

func (c *shConverter) fresh(prefix string) string {
	c.counter++
	return fmt.Sprintf("%s%d", prefix, c.counter)
}

func (c *shConverter) recordType(name string, typ shType) error {
	if typ.Dynamic {
		return fmt.Errorf("%w: StableHLO value %q has a dynamic shape; the subset requires static shapes", errs.ErrUnsupportedOperation, name)
	}
	dt, err := typ.dtype()
	if err != nil {
		return err
	}
	if typ.Dims == nil {
		c.shapes[name] = []int64{}
	} else {
		c.shapes[name] = append([]int64(nil), typ.Dims...)
	}
	c.dtypes[name] = dt
	// Daftarkan langsung ke model (pola importer) agar validasi builder
	// pada node berikut membaca dtype/skala nilai antara yang benar —
	// mis. Reshape(data, shapeInit) tidak boleh membaca dtype int64
	// dari initializer shape.
	c.model.types[name] = dt
	c.model.shapes[name] = append([]int64(nil), c.shapes[name]...)
	return nil
}

func (c *shConverter) emit(opType string, inputs []string, attrs map[string]ONNXAttribute, outName string) error {
	node := ONNXNode{
		Name:       c.fresh("n"),
		OpType:     opType,
		Inputs:     inputs,
		Outputs:    []string{outName},
		Attributes: attrs,
	}
	if node.Attributes == nil {
		node.Attributes = map[string]ONNXAttribute{}
	}
	return c.model.AddNode(node)
}

// makeInt64Const membuat initializer int64 baru (shape/axes) dan
// mengembalikan namanya. Tensor asal dimiliki konverter sampai akhir
// konversi (model menyimpan salinan).
func (c *shConverter) makeInt64Const(values []int64, dims ...int64) (string, error) {
	value, err := tensor.From(append([]int64(nil), values...), dims...)
	if err != nil {
		return "", err
	}
	c.constOwned = append(c.constOwned, value)
	name := c.fresh("c")
	if err := c.model.SetInitializer(name, value); err != nil {
		return "", err
	}
	return name, nil
}

// makeOnes membuat initializer berisi satu untuk broadcast via Mul.
func (c *shConverter) makeOnes(dt dtype.DType, dims []int64) (string, error) {
	numel, overflow := checkedTensorElements(dims, c.limits.MaxElements)
	if overflow {
		return "", &ResourceLimitError{Limit: "stablehlo_elements", Actual: -1, Allowed: c.limits.MaxElements}
	}
	count := int(numel)
	var value *tensor.Tensor
	var err error
	switch dt {
	case dtype.Float32:
		vals := make([]float32, count)
		for i := range vals {
			vals[i] = 1
		}
		value, err = tensor.From(vals, dims...)
	case dtype.Float64:
		vals := make([]float64, count)
		for i := range vals {
			vals[i] = 1
		}
		value, err = tensor.From(vals, dims...)
	case dtype.Int32:
		vals := make([]int32, count)
		for i := range vals {
			vals[i] = 1
		}
		value, err = tensor.From(vals, dims...)
	case dtype.Int64:
		vals := make([]int64, count)
		for i := range vals {
			vals[i] = 1
		}
		value, err = tensor.From(vals, dims...)
	case dtype.Int8:
		vals := make([]int8, count)
		for i := range vals {
			vals[i] = 1
		}
		value, err = tensor.From(vals, dims...)
	case dtype.Uint8:
		vals := make([]uint8, count)
		for i := range vals {
			vals[i] = 1
		}
		value, err = tensor.From(vals, dims...)
	default:
		return "", fmt.Errorf("%w: StableHLO broadcast for dtype %s is unsupported", errs.ErrUnsupportedDType, dt)
	}
	if err != nil {
		return "", err
	}
	c.constOwned = append(c.constOwned, value)
	name := c.fresh("ones")
	if err := c.model.SetInitializer(name, value); err != nil {
		return "", err
	}
	return name, nil
}
