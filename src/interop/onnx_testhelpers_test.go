package interop

import (
	"encoding/binary"
	"math"
)

func pbVarintRaw(value uint64) []byte {
	buffer := make([]byte, 0, 10)
	for value >= 0x80 {
		buffer = append(buffer, byte(value)|0x80)
		value >>= 7
	}
	return append(buffer, byte(value))
}

func pbVarint(field int, value uint64) []byte {
	buffer := pbVarintRaw(uint64(field<<3) | pbWireVarint)
	return append(buffer, pbVarintRaw(value)...)
}

func pbBytes(field int, value []byte) []byte {
	buffer := pbVarintRaw(uint64(field<<3) | pbWireBytes)
	buffer = append(buffer, pbVarintRaw(uint64(len(value)))...)
	return append(buffer, value...)
}

func pbString(field int, value string) []byte {
	return pbBytes(field, []byte(value))
}

func pbMessage(field int, value []byte) []byte { return pbBytes(field, value) }

func pbFixed32(field int, value float32) []byte {
	buffer := []byte{byte(field<<3) | pbWire32}
	var raw [4]byte
	binary.LittleEndian.PutUint32(raw[:], math.Float32bits(value))
	return append(buffer, raw[:]...)
}

func onnxTypeProto(elemType uint64, dims ...int64) []byte {
	shape := make([]byte, 0)
	for _, dim := range dims {
		dimension := pbVarint(1, uint64(dim))
		shape = append(shape, pbMessage(1, dimension)...)
	}
	tensorType := append([]byte(nil), pbVarint(1, elemType)...)
	if dims != nil {
		tensorType = append(tensorType, pbMessage(2, shape)...)
	}
	return pbMessage(1, tensorType)
}

func onnxValueInfo(name string, elemType uint64, dims ...int64) []byte {
	value := pbString(1, name)
	return append(value, pbMessage(2, onnxTypeProto(elemType, dims...))...)
}

func onnxRawInitializer(name string, dims []int64, elemType uint64, raw []byte) []byte {
	value := make([]byte, 0)
	for _, dim := range dims {
		value = append(value, pbVarint(1, uint64(dim))...)
	}
	value = append(value, pbVarint(2, elemType)...)
	value = append(value, pbString(4, name)...)
	return append(value, pbBytes(5, raw)...)
}

func onnxNode(name, op string, inputs, outputs []string) []byte {
	return onnxNodeWithAttrs(name, op, inputs, outputs, nil)
}

func onnxNodeWithAttrs(name, op string, inputs, outputs []string, attributes [][]byte) []byte {
	value := pbString(1, name)
	for _, input := range inputs {
		value = append(value, pbString(2, input)...)
	}
	for _, output := range outputs {
		value = append(value, pbString(3, output)...)
	}
	value = append(value, pbString(5, op)...)
	for _, attribute := range attributes {
		value = append(value, pbMessage(6, attribute)...)
	}
	return value
}

func onnxGraph(inputs, outputs, nodes, initializers [][]byte) []byte {
	graph := pbString(2, "graph")
	for _, node := range nodes {
		graph = append(graph, pbMessage(1, node)...)
	}
	for _, initializer := range initializers {
		graph = append(graph, pbMessage(5, initializer)...)
	}
	for _, input := range inputs {
		graph = append(graph, pbMessage(11, input)...)
	}
	for _, output := range outputs {
		graph = append(graph, pbMessage(12, output)...)
	}
	return graph
}

func onnxModelBytes(irVersion, opset int64, graph []byte) []byte {
	model := pbVarint(1, uint64(irVersion))
	opsetImport := append(pbString(1, ""), pbVarint(2, uint64(opset))...)
	model = append(model, pbMessage(2, opsetImport)...)
	return append(model, pbMessage(7, graph)...)
}

func float32Raw(values ...float32) []byte {
	raw := make([]byte, 4*len(values))
	for i, value := range values {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(value))
	}
	return raw
}

func simpleONNXModel() []byte {
	graph := onnxGraph(
		[][]byte{onnxValueInfo("x", 1, 2)},
		[][]byte{onnxValueInfo("y", 1, 2)},
		[][]byte{onnxNode("add", "Add", []string{"x", "w"}, []string{"y"})},
		[][]byte{onnxRawInitializer("w", []int64{2}, 1, float32Raw(2, 3))},
	)
	return onnxModelBytes(8, 13, graph)
}
