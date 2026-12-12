package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// cloneDims menyalin dimensi bentuk internal (boleh berisi -1 untuk
// dimensi dinamis yang hanya pelacakan rank/konversi spasial butuh).
func cloneDims(dims []int64) []int64 {
	if dims == nil {
		return nil
	}
	return append([]int64(nil), dims...)
}

// tfBroadcastDims adalah broadcast bentuk pelacakan yang toleran
// dimensi dinamis (-1 sebagai wildcard). Dipakai hanya untuk pelacakan
// bentuk internal konverter; validasi akhir tetap pada validator ONNX.
func tfBroadcastDims(a, b []int64) ([]int64, error) {
	rank := len(a)
	if len(b) > rank {
		rank = len(b)
	}
	out := make([]int64, rank)
	for i := 0; i < rank; i++ {
		da, db := int64(1), int64(1)
		if ia := i - (rank - len(a)); ia >= 0 {
			da = a[ia]
		}
		if ib := i - (rank - len(b)); ib >= 0 {
			db = b[ib]
		}
		switch {
		case da == -1:
			out[i] = db
		case db == -1:
			out[i] = da
		case da == 1:
			out[i] = db
		case db == 1:
			out[i] = da
		case da == db:
			out[i] = da
		default:
			return nil, fmt.Errorf("%w: bentuk %v dan %v tidak dapat dibroadcast", errs.ErrInvalidArgument, a, b)
		}
	}
	return out, nil
}

// tfMatMulDims menghitung bentuk pelacakan MatMul toleran -1.
func tfMatMulDims(a, b []int64) ([]int64, error) {
	if len(a) < 2 || len(b) < 2 {
		return nil, fmt.Errorf("%w: MatMul hanya mendukung pelacakan rank>=2", errs.ErrInvalidArgument)
	}
	if a[len(a)-1] != -1 && b[len(b)-2] != -1 && a[len(a)-1] != b[len(b)-2] {
		return nil, fmt.Errorf("%w: MatMul dimensi tidak cocok: %d vs %d", errs.ErrInvalidArgument, a[len(a)-1], b[len(b)-2])
	}
	batch, err := tfBroadcastDims(a[:len(a)-2], b[:len(b)-2])
	if err != nil {
		return nil, err
	}
	out := append([]int64(nil), batch...)
	out = append(out, a[len(a)-2], b[len(b)-1])
	return out, nil
}

// constTensorByONNXName mencari tensor Const berdasarkan nama nilai ONNX
// hasil konversi (nama initializer), deterministik terhadap nama node TF.
func (c *tfConverter) constTensorByONNXName(onnxName string) (*tfTensorData, bool) {
	for _, node := range c.graph.Nodes {
		if node.Op != "Const" {
			continue
		}
		if c.outputNameFor(node.Name) == onnxName {
			return c.constTensorData(node.Name)
		}
	}
	return nil, false
}

// tfSpatialPair mengekstrak pasangan spasial [h, w] dari atribut TF yang
// berformat 2 elemen ([h, w]) atau 4 elemen ([1, h, w, 1] untuk
// N-batch/channel). Stride/dilation pada batch/channel selain 1 ditolak.
func tfSpatialPair(values []int64, fallback []int64, label string) ([]int64, error) {
	if len(values) == 0 {
		return append([]int64(nil), fallback...), nil
	}
	if len(values) == 2 {
		return append([]int64(nil), values...), nil
	}
	if len(values) == 4 {
		if values[0] != 1 || values[3] != 1 {
			return nil, fmt.Errorf("%w: TensorFlow %s %v has non-unit batch/channel entry, outside the frozen subset", errs.ErrUnsupportedOperation, label, values)
		}
		return []int64{values[1], values[2]}, nil
	}
	return nil, fmt.Errorf("%w: TensorFlow %s %v must have 2 or 4 elements", errs.ErrInvalidArgument, label, values)
}

func attrInt64s(node tfNodeDef, name string) ([]int64, bool) {
	attr, ok := node.Attrs[name]
	if !ok || attr.Kind != "list_i" {
		return nil, false
	}
	return append([]int64(nil), attr.ListI...), true
}

func attrIntVal(node tfNodeDef, name string, fallback int64) int64 {
	attr, ok := node.Attrs[name]
	if !ok {
		return fallback
	}
	if attr.Kind == "i" {
		return attr.Int
	}
	return fallback
}

func attrBoolVal(node tfNodeDef, name string) bool {
	attr, ok := node.Attrs[name]
	return ok && attr.Kind == "b" && attr.Bool
}

func attrStringVal(node tfNodeDef, name string) string {
	attr, ok := node.Attrs[name]
	if !ok || attr.Kind != "s" {
		return ""
	}
	return attr.Str
}
