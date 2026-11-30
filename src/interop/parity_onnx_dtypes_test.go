package interop

import (
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func assertONNXInitializerParity[T tensor.Element](t *testing.T, values []T, dimensions ...int64) {
	t.Helper()
	value, err := tensor.From(values, dimensions...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer value.Close()
	metadata, err := value.Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	model, err := NewONNXModel(8, 13, "parity")
	if err != nil {
		t.Fatalf("NewONNXModel: %v", err)
	}
	defer model.Close()
	if err := model.SetInitializer("w", value); err != nil {
		t.Fatalf("SetInitializer: %v", err)
	}
	if err := model.AddOutput(ONNXValueInfo{Name: "w", DType: metadata.DType(), Shape: dimensions}); err != nil {
		t.Fatalf("AddOutput: %v", err)
	}
	data, err := MarshalONNX(model)
	if err != nil {
		t.Fatalf("MarshalONNX: %v", err)
	}
	parsed, err := ParseONNX(data, DefaultONNXLimits())
	if err != nil {
		t.Fatalf("ParseONNX: %v", err)
	}
	defer parsed.Close()
	gotTensor, err := parsed.Initializer("w")
	if err != nil {
		t.Fatalf("Initializer: %v", err)
	}
	defer gotTensor.Close()
	got, err := tensor.Read[T](gotTensor)
	if err != nil {
		t.Fatalf("tensor.Read: %v", err)
	}
	if !reflect.DeepEqual(got, values) {
		t.Fatalf("values = %v, want %v", got, values)
	}
}

func TestONNXInitializerDtypeParity(t *testing.T) {
	cases := []struct {
		name   string
		verify func(*testing.T)
	}{
		{"bool", func(t *testing.T) { assertONNXInitializerParity(t, []bool{false, true, true}, 3) }},
		{"int8", func(t *testing.T) { assertONNXInitializerParity(t, []int8{-1, 0, 7}, 3) }},
		{"uint8", func(t *testing.T) { assertONNXInitializerParity(t, []uint8{0, 1, 255}, 3) }},
		{"int16", func(t *testing.T) { assertONNXInitializerParity(t, []int16{-300, 0, 300}, 3) }},
		{"uint16", func(t *testing.T) { assertONNXInitializerParity(t, []uint16{0, 300, 65535}, 3) }},
		{"int32", func(t *testing.T) { assertONNXInitializerParity(t, []int32{-70000, 0, 70000}, 3) }},
		{"uint32", func(t *testing.T) { assertONNXInitializerParity(t, []uint32{0, 70000, 4294967295}, 3) }},
		{"int64", func(t *testing.T) { assertONNXInitializerParity(t, []int64{-1 << 40, 0, 1 << 40}, 3) }},
		{"uint64", func(t *testing.T) { assertONNXInitializerParity(t, []uint64{0, 1 << 40, 1<<64 - 1}, 3) }},
		{"float32", func(t *testing.T) { assertONNXInitializerParity(t, []float32{-1.5, 0, 2.5}, 3) }},
		{"float64", func(t *testing.T) { assertONNXInitializerParity(t, []float64{-1.5, 0, 2.5}, 3) }},
		{"float16", func(t *testing.T) { assertONNXInitializerParity(t, []tensor.Float16Bits{0, 15360, 20224}, 3) }},
		{"bfloat16", func(t *testing.T) { assertONNXInitializerParity(t, []tensor.BFloat16Bits{0, 16256, 16672}, 3) }},
	}
	for _, tc := range cases {
		t.Run(tc.name, tc.verify)
	}
}
