package interop

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

func parseTFAttrValue(r *pbReader, limits ONNXLimits) (attr tfAttrValue, err error) {
	defer func() {
		if err != nil && attr.TensorData != nil && attr.TensorData.cached != nil {
			_ = attr.TensorData.cached.Close()
			attr.TensorData.cached = nil
		}
	}()
	setKind := func(kind string) error {
		if attr.Kind != "" {
			return fmt.Errorf("%w: AttrValue has multiple value fields (%q then %q)", errs.ErrInvalidSerialization, attr.Kind, kind)
		}
		attr.Kind = kind
		return nil
	}
	err = r.subMessage("tensorflow AttrValue", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, ferr := inner.tag()
			if ferr != nil {
				return ferr
			}
			switch field {
			case 1: // list
				if wire != pbWireBytes {
					return fmt.Errorf("%w: AttrValue.list must be a message", errs.ErrInvalidSerialization)
				}
				if attr.Kind != "" {
					return fmt.Errorf("%w: AttrValue has multiple value fields", errs.ErrInvalidSerialization)
				}
				if ferr := parseTFListValue(inner, limits, &attr); ferr != nil {
					return ferr
				}
			case 2: // s bytes
				text, ferr := readStringField(inner, wire, limits.MaxStringBytes, "attr string")
				if ferr != nil {
					return ferr
				}
				if ferr := setKind("s"); ferr != nil {
					return ferr
				}
				attr.Str = text
			case 3: // i
				if wire != pbWireVarint {
					return fmt.Errorf("%w: AttrValue.i must be varint", errs.ErrInvalidSerialization)
				}
				v, ferr := inner.varint()
				if ferr != nil {
					return ferr
				}
				if ferr := setKind("i"); ferr != nil {
					return ferr
				}
				attr.Int = int64(v)
			case 4: // f fixed32
				if wire != pbWire32 {
					return fmt.Errorf("%w: AttrValue.f must be fixed32", errs.ErrInvalidSerialization)
				}
				start := inner.pos
				if ferr := inner.skipFixed(4); ferr != nil {
					return ferr
				}
				if ferr := setKind("f"); ferr != nil {
					return ferr
				}
				attr.Float = math.Float32frombits(binary.LittleEndian.Uint32(inner.data[start:]))
			case 5: // b bool
				if wire != pbWireVarint {
					return fmt.Errorf("%w: AttrValue.b must be varint", errs.ErrInvalidSerialization)
				}
				v, ferr := inner.varint()
				if ferr != nil {
					return ferr
				}
				if ferr := setKind("b"); ferr != nil {
					return ferr
				}
				attr.Bool = v != 0
			case 6: // type enum
				if wire != pbWireVarint {
					return fmt.Errorf("%w: AttrValue.type must be varint", errs.ErrInvalidSerialization)
				}
				v, ferr := inner.varint()
				if ferr != nil {
					return ferr
				}
				if ferr := setKind("type"); ferr != nil {
					return ferr
				}
				attr.Type = int64(v)
			case 7: // shape
				if wire != pbWireBytes {
					return fmt.Errorf("%w: AttrValue.shape must be a message", errs.ErrInvalidSerialization)
				}
				shape, ferr := parseTFTensorShape(inner, limits)
				if ferr != nil {
					return ferr
				}
				if ferr := setKind("shape"); ferr != nil {
					return ferr
				}
				attr.Shape = shape
			case 8: // tensor
				if wire != pbWireBytes {
					return fmt.Errorf("%w: AttrValue.tensor must be a message", errs.ErrInvalidSerialization)
				}
				tensorData, ferr := parseTFTensorProto(inner, limits)
				if ferr != nil {
					return ferr
				}
				if ferr := setKind("tensor"); ferr != nil {
					return ferr
				}
				attr.TensorData = tensorData
			default:
				if ferr := inner.skip(wire); ferr != nil {
					return ferr
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return tfAttrValue{}, err
	}
	// AttrValue kosong (pesan tanpa field) muncul pada graf TF nyata
	// untuk attr tanpa nilai; konverter memperlakukannya sebagai attr
	// tak dikenal dan menolak di titik pakai bila memang dibutuhkan.
	return attr, nil
}

func parseTFListValue(r *pbReader, limits ONNXLimits, attr *tfAttrValue) error {
	return r.subMessage("tensorflow AttrValue.ListValue", func(inner *pbReader) error {
		count := 0
		setListKind := func(kind string) error {
			if attr.Kind != "" && attr.Kind != kind {
				return fmt.Errorf("%w: AttrValue.ListValue mixes %q and %q", errs.ErrInvalidSerialization, attr.Kind, kind)
			}
			attr.Kind = kind
			return nil
		}
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 3: // i repeated int64 packed/unpacked
				values, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				if err := setListKind("list_i"); err != nil {
					return err
				}
				attr.ListI = append(attr.ListI, values...)
			case 4: // f repeated float packed/unpacked
				values, err := readPackedFloat32s(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				if err := setListKind("list_f"); err != nil {
					return err
				}
				attr.ListF = append(attr.ListF, values...)
			case 5: // b repeated bool packed varints
				values, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				if err := setListKind("list_b"); err != nil {
					return err
				}
				for _, v := range values {
					attr.ListB = append(attr.ListB, v != 0)
				}
			case 6: // type repeated enum packed varints
				values, err := readPackedVarints(inner, wire, &count, limits.MaxElements)
				if err != nil {
					return err
				}
				if err := setListKind("list_type"); err != nil {
					return err
				}
				attr.ListType = append(attr.ListType, values...)
			case 2: // s repeated bytes
				text, err := readStringField(inner, wire, limits.MaxStringBytes, "attr list string")
				if err != nil {
					return err
				}
				if err := setListKind("list_s"); err != nil {
					return err
				}
				count++
				if int64(count) > limits.MaxElements {
					return resourceCountLimit64("tensorflow_attr_list_strings", int64(count), limits.MaxElements)
				}
				attr.ListS = append(attr.ListS, text)
			case 7, 8, 9: // shape / tensor / func lists: dikonsumsi, isi tak disimpan
				kind := "list_shape"
				if field == 8 {
					kind = "list_tensor"
				} else if field == 9 {
					kind = "list_func"
				}
				if err := setListKind(kind); err != nil {
					return err
				}
				if err := inner.skip(wire); err != nil {
					return err
				}
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		if err := inner.done(); err != nil {
			return err
		}
		if attr.Kind == "" {
			// ListValue kosong (mis. explicit_paddings=[]) adalah nilai
			// oneof yang sah; attr tak dikenal diabaikan konverter.
			attr.Kind = "list_empty"
		}
		return nil
	})
}

// closeTFGraphTensors menutup tensor owned hasil parsing pada semua attr
// tensor graf. Dipanggil sekali oleh pemilik graf parse (konverter setelah
// menyalin initializer, atau jalur error parser) — tidak pernah dua kali
// pada graf yang sama karena pemanggil menolkan kepemilikan sesudahnya.
func closeTFGraphTensors(graph tfGraphDef) {
	for _, node := range graph.Nodes {
		for key, attr := range node.Attrs {
			if attr.Kind == "tensor" && attr.TensorData != nil && attr.TensorData.cached != nil {
				_ = attr.TensorData.cached.Close()
				attr.TensorData.cached = nil
				node.Attrs[key] = attr
			}
		}
	}
}

func parseTFNodeDef(r *pbReader, limits ONNXLimits) (node tfNodeDef, err error) {
	node.Attrs = make(map[string]tfAttrValue)
	defer func() {
		if err != nil {
			closeTFGraphTensors(tfGraphDef{Nodes: []tfNodeDef{node}})
		}
	}()
	err = r.subMessage("tensorflow NodeDef", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 1:
				node.Name, err = readStringField(inner, wire, limits.MaxStringBytes, "node name")
				if err != nil {
					return err
				}
			case 2:
				node.Op, err = readStringField(inner, wire, limits.MaxStringBytes, "node op")
				if err != nil {
					return err
				}
			case 3:
				var input string
				input, err = readStringField(inner, wire, limits.MaxStringBytes, "node input")
				if err != nil {
					return err
				}
				node.Inputs = append(node.Inputs, input)
				if len(node.Inputs) > limits.MaxInputs {
					return resourceCountLimit("tensorflow_node_inputs", len(node.Inputs), limits.MaxInputs)
				}
			case 4: // device: dibaca terbatas dan diabaikan (subset CPU)
				if _, err := readStringField(inner, wire, limits.MaxStringBytes, "node device"); err != nil {
					return err
				}
			case 5: // attr map entry
				if wire != pbWireBytes {
					return fmt.Errorf("%w: NodeDef.attr must be a message", errs.ErrInvalidSerialization)
				}
				if err := inner.subMessage("tensorflow NodeDef.attr entry", func(entry *pbReader) error {
					var key string
					var value tfAttrValue
					var haveValue bool
					for entry.pos < len(entry.data) {
						ef, ew, err := entry.tag()
						if err != nil {
							return err
						}
						switch ef {
						case 1:
							key, err = readStringField(entry, ew, limits.MaxStringBytes, "attr key")
							if err != nil {
								return err
							}
						case 2:
							if ew != pbWireBytes {
								return fmt.Errorf("%w: attr value must be a message", errs.ErrInvalidSerialization)
							}
							value, err = parseTFAttrValue(entry, limits)
							if err != nil {
								return err
							}
							haveValue = true
						default:
							if err := entry.skip(ew); err != nil {
								return err
							}
						}
					}
					if err := entry.done(); err != nil {
						return err
					}
					if key == "" {
						return fmt.Errorf("%w: NodeDef attr entry has empty key", errs.ErrInvalidSerialization)
					}
					if !haveValue {
						return fmt.Errorf("%w: NodeDef attr %q has no value", errs.ErrInvalidSerialization, key)
					}
					if _, dup := node.Attrs[key]; dup {
						return fmt.Errorf("%w: duplicate NodeDef attr %q", errs.ErrInvalidSerialization, key)
					}
					node.Attrs[key] = value
					return nil
				}); err != nil {
					return err
				}
				if len(node.Attrs) > limits.MaxAttributes {
					return resourceCountLimit("tensorflow_attrs", len(node.Attrs), limits.MaxAttributes)
				}
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return tfNodeDef{}, err
	}
	if node.Name == "" || node.Op == "" {
		err = fmt.Errorf("%w: NodeDef requires name and op", errs.ErrInvalidSerialization)
		return tfNodeDef{}, err
	}
	return node, nil
}
