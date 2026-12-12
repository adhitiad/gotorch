package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (c *tfConverter) buildInputs() error {
	for _, node := range c.graph.Nodes {
		if node.Op != "Placeholder" {
			continue
		}
		dtAttr, ok := node.Attrs["dtype"]
		if !ok || dtAttr.Kind != "type" {
			return fmt.Errorf("%w: TensorFlow Placeholder %q requires a dtype attribute", errs.ErrInvalidSerialization, node.Name)
		}
		dt, err := tfDataType(dtAttr.Type)
		if err != nil {
			return err
		}
		info := ONNXValueInfo{Name: c.onnxName(node.Name), DType: dt}
		if shapeAttr, present := node.Attrs["shape"]; present && shapeAttr.Kind == "shape" && !shapeAttr.Shape.UnknownRank {
			// Bentuk internal konverter menyimpan -1 apa adanya agar
			// rank dan dimensi spasial tetap terlacak; deklarasi ONNX
			// hanya known bila semua dimensi statis.
			c.shapes[info.Name] = append([]int64(nil), shapeAttr.Shape.Dims...)
			if tfDimsAllKnown(shapeAttr.Shape.Dims) {
				info.Shape = append([]int64(nil), shapeAttr.Shape.Dims...)
				info.ShapeKnown = true
			}
		}
		if err := c.model.AddInput(info); err != nil {
			return err
		}
		c.dtypes[info.Name] = dt
		c.alias[node.Name] = info.Name
	}
	return nil
}

func (c *tfConverter) resolveOutputs(outputNames []string) ([]string, error) {
	if len(outputNames) > 0 {
		out := make([]string, 0, len(outputNames))
		for _, ref := range outputNames {
			base, port, _, err := tfTensorPort(ref)
			if err != nil {
				return nil, err
			}
			if port != 0 {
				return nil, fmt.Errorf("%w: TensorFlow output %q uses port %d, only port 0 is in the frozen subset", errs.ErrUnsupportedOperation, ref, port)
			}
			onnxName := c.onnxName(base)
			if _, isNode := c.byName[base]; !isNode {
				if _, isConst := c.constTensorData(base); !isConst {
					return nil, fmt.Errorf("%w: TensorFlow output %q does not exist in graph", errs.ErrInvalidArgument, ref)
				}
			}
			out = append(out, onnxName)
		}
		return out, nil
	}
	// Inferensi sink dalam urutan node: output node yang tidak dikonsumsi
	// node lain (Const/Placeholder/NoOp tidak pernah menjadi output graf).
	var out []string
	seen := make(map[string]bool)
	for _, node := range c.graph.Nodes {
		switch node.Op {
		case "Const", "Placeholder", "NoOp":
			continue
		}
		if c.consumed[node.Name] {
			continue
		}
		name := c.onnxName(node.Name)
		if seen[name] {
			continue
		}
		seen[name] = true
		out = append(out, name)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%w: TensorFlow graph has no inferable outputs; name them explicitly", errs.ErrInvalidArgument)
	}
	return out, nil
}

// constTensorData mengembalikan data TensorProto node Const tanpa
// mematerialisasi tensor (cek keberadaan saja untuk resolveOutputs dan
// dataInputs).
func (c *tfConverter) constTensorData(nodeName string) (*tfTensorData, bool) {
	node, ok := c.byName[nodeName]
	if !ok || node.Op != "Const" {
		return nil, false
	}
	attr, present := node.Attrs["value"]
	if !present || attr.Kind != "tensor" || attr.TensorData == nil {
		return nil, false
	}
	return attr.TensorData, true
}

// constTensor materializes (meminjam cache data) untuk titik pakai yang
// benar-benar butuh nilai tensor.
func (c *tfConverter) constTensor(nodeName string) (*tensor.Tensor, bool, error) {
	data, ok := c.constTensorData(nodeName)
	if !ok {
		return nil, false, nil
	}
	value, err := data.materialize()
	if err != nil {
		return nil, true, err
	}
	return value, true, nil
}

// dataInputs menguraikan input data node (menandai konsumsi, melewati
// dependensi kontrol) ke nama nilai ONNX.
func (c *tfConverter) dataInputs(node tfNodeDef) ([]string, error) {
	var out []string
	for _, ref := range node.Inputs {
		base, port, control, err := tfTensorPort(ref)
		if err != nil {
			return nil, err
		}
		if control {
			continue
		}
		if port != 0 {
			return nil, fmt.Errorf("%w: TensorFlow input %q port %d is outside the frozen subset (single-output ops only)", errs.ErrUnsupportedOperation, ref, port)
		}
		if _, exists := c.byName[base]; !exists {
			if _, isConst := c.constTensorData(base); !isConst {
				return nil, fmt.Errorf("%w: TensorFlow input %q does not exist in graph", errs.ErrInvalidArgument, ref)
			}
		}
		c.consumed[base] = true
		out = append(out, c.onnxName(base))
	}
	return out, nil
}
