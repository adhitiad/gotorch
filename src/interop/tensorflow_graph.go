package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Parser GraphDef/SavedModel TensorFlow (T42.2) dengan batas yang sama
// seperti importer ONNX (ONNXLimits dipakai bersama sebagai budget
// parsing). Field number protobuf dipin dari descriptor resmi TF 2.22
// (probe sesi T42.2, lihat audit).

type tfTensorShape struct {
	Dims        []int64
	UnknownRank bool
}

type tfAttrValue struct {
	Kind  string // "i","f","b","s","type","shape","tensor","list_i","list_f","list_b","list_type","list_shape"
	Int   int64
	Float float32
	Bool  bool
	Str   string
	Type  int64
	Shape tfTensorShape
	// TensorData adalah representasi TensorProto terurai yang belum
	// dimaterialisasi (materialisasi lazy di titik pakai konverter).
	TensorData *tfTensorData
	ListI      []int64
	ListF      []float32
	ListB      []bool
	ListType   []int64
	ListS      []string
}

type tfNodeDef struct {
	Name   string
	Op     string
	Inputs []string
	Attrs  map[string]tfAttrValue
}

type tfGraphDef struct {
	Nodes []tfNodeDef
}

// tfDataType memetakan enum tensorflow.DataType ke dtype GoTorch. Tipe
// string/complex/quantized/resource tidak didukung subset ini.
func tfDataType(enum int64) (dtype.DType, error) {
	switch enum {
	case 1:
		return dtype.Float32, nil
	case 2:
		return dtype.Float64, nil
	case 3:
		return dtype.Int32, nil
	case 4:
		return dtype.Uint8, nil
	case 5:
		return dtype.Int16, nil
	case 6:
		return dtype.Int8, nil
	case 9:
		return dtype.Int64, nil
	case 10:
		return dtype.Bool, nil
	case 14:
		return dtype.BFloat16, nil
	case 17:
		return dtype.Uint16, nil
	case 19:
		return dtype.Float16, nil
	case 22:
		return dtype.Uint32, nil
	case 23:
		return dtype.Uint64, nil
	default:
		return dtype.Invalid, fmt.Errorf("%w: TensorFlow dtype enum %d is unsupported in frozen-graph subset", errs.ErrUnsupportedDType, enum)
	}
}

func parseTFTensorShape(r *pbReader, limits ONNXLimits) (tfTensorShape, error) {
	var shape tfTensorShape
	count := 0
	err := r.subMessage("tensorflow TensorShapeProto", func(inner *pbReader) error {
		for inner.pos < len(inner.data) {
			field, wire, err := inner.tag()
			if err != nil {
				return err
			}
			switch field {
			case 2: // dim (repeated Dim)
				if wire != pbWireBytes {
					return fmt.Errorf("%w: TensorShapeProto.dim must be a message", errs.ErrInvalidSerialization)
				}
				if err := inner.subMessage("tensorflow TensorShapeProto.Dim", func(dimReader *pbReader) error {
					var dimSize int64 = -1
					for dimReader.pos < len(dimReader.data) {
						df, dwire, err := dimReader.tag()
						if err != nil {
							return err
						}
						switch df {
						case 1:
							if dwire != pbWireVarint {
								return fmt.Errorf("%w: TensorShapeProto.Dim.size must be varint", errs.ErrInvalidSerialization)
							}
							v, err := dimReader.varint()
							if err != nil {
								return err
							}
							dimSize = int64(v)
						case 2:
							if _, err := readStringField(dimReader, dwire, limits.MaxStringBytes, "dim name"); err != nil {
								return err
							}
						default:
							if err := dimReader.skip(dwire); err != nil {
								return err
							}
						}
					}
					if err := dimReader.done(); err != nil {
						return err
					}
					shape.Dims = append(shape.Dims, dimSize)
					count++
					if count > limits.MaxDims {
						return resourceCountLimit("tensorflow_dims", count, limits.MaxDims)
					}
					return nil
				}); err != nil {
					return err
				}
			case 3: // unknown_rank bool
				if wire != pbWireVarint {
					return fmt.Errorf("%w: TensorShapeProto.unknown_rank must be varint", errs.ErrInvalidSerialization)
				}
				v, err := inner.varint()
				if err != nil {
					return err
				}
				shape.UnknownRank = v != 0
			default:
				if err := inner.skip(wire); err != nil {
					return err
				}
			}
		}
		return inner.done()
	})
	if err != nil {
		return tfTensorShape{}, err
	}
	return shape, nil
}

func tfTensorElementSize(dt dtype.DType) int64 {
	switch dt {
	case dtype.Float32, dtype.Int32, dtype.Uint32:
		return 4
	case dtype.Float64, dtype.Int64, dtype.Uint64:
		return 8
	case dtype.Float16, dtype.BFloat16, dtype.Int16, dtype.Uint16:
		return 2
	case dtype.Uint8, dtype.Int8, dtype.Bool:
		return 1
	default:
		return 0
	}
}

// decodeTFTensorContent memvalidasi numel bentuk terhadap batas elemen
// dan mengembalikan jumlah elemen.
func tfCheckedNumel(shape tfTensorShape, limits ONNXLimits, label string) (int64, error) {
	if shape.UnknownRank {
		return 0, fmt.Errorf("%w: %s has unknown rank", errs.ErrInvalidArgument, label)
	}
	dims := make([]int64, len(shape.Dims))
	for i, d := range shape.Dims {
		if d < 0 {
			return 0, fmt.Errorf("%w: %s has unknown dimension %d", errs.ErrInvalidArgument, label, d)
		}
		dims[i] = d
	}
	elements, overflow := checkedTensorElements(dims, limits.MaxElements)
	if overflow {
		return 0, &ResourceLimitError{Limit: "tensorflow_elements", Actual: -1, Allowed: limits.MaxElements}
	}
	return elements, nil
}

// tfTensorData adalah TensorProto hasil parsing tanpa membangun tensor:
// validasi dtype dan isi (panjang content, jumlah elemen per field)
// deferred ke materialize() sehingga Const mati yang tipenya di luar
// subset tidak menggagalkan parsing graf yang sehat, dan prescan
// operator konverter berjalan lebih dulu.
type tfTensorData struct {
	enumValue  int64
	dims       []int64
	numel      int64
	content    []byte
	floatVals  []float32
	doubleVals []float64
	intVals    []int64
	int64Vals  []int64
	boolVals   []bool
	halfVals   []int64
	uint32Vals []int64
	uint64Vals []int64
	cached     *tensor.Tensor
}

// materialize membangun (sekali) tensor owned dari data terurai.
// Hasil cache dimiliki data dan ditutup pemilik graf parse lewat
// closeTFGraphTensors; pemanggil meminjamnya selama konversi.
func (d *tfTensorData) materialize() (*tensor.Tensor, error) {
	if d.cached != nil {
		return d.cached, nil
	}
	dt, err := tfDataType(d.enumValue)
	if err != nil {
		return nil, err
	}
	value, err := buildTFTensor(dt, d.dims, d.numel, d.content, d.floatVals, d.doubleVals, d.intVals, d.int64Vals, d.boolVals, d.halfVals, d.uint32Vals, d.uint64Vals)
	if err != nil {
		return nil, err
	}
	d.cached = value
	return value, nil
}

func parseTFGraphDefBytes(data []byte, limits ONNXLimits) (graph tfGraphDef, err error) {
	reader := newPBReader(data, limits, 0)
	defer func() {
		if err != nil {
			closeTFGraphTensors(graph)
		}
	}()
	for reader.pos < len(reader.data) {
		field, wire, ferr := reader.tag()
		if ferr != nil {
			err = ferr
			return tfGraphDef{}, err
		}
		switch field {
		case 1:
			if wire != pbWireBytes {
				err = fmt.Errorf("%w: GraphDef.node must be a message", errs.ErrInvalidSerialization)
				return tfGraphDef{}, err
			}
			node, ferr := parseTFNodeDef(reader, limits)
			if ferr != nil {
				err = ferr
				return tfGraphDef{}, err
			}
			graph.Nodes = append(graph.Nodes, node)
			if len(graph.Nodes) > limits.MaxNodes {
				err = resourceCountLimit("tensorflow_nodes", len(graph.Nodes), limits.MaxNodes)
				return tfGraphDef{}, err
			}
		default:
			if ferr := reader.skip(wire); ferr != nil {
				err = ferr
				return tfGraphDef{}, err
			}
		}
	}
	if err = reader.done(); err != nil {
		return tfGraphDef{}, err
	}
	return graph, nil
}
