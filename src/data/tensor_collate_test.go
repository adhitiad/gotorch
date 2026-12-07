package data

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func tensorDims(t *testing.T, value *tensor.Tensor) []int64 {
	t.Helper()
	meta, err := value.Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	return meta.Shape().Dims()
}

func TestCollateNumericTensorsRightPad(t *testing.T) {
	samples := []Sample{
		mustSample(t, map[string]any{"x": []float64{1, 2}}),
		mustSample(t, map[string]any{"x": []float32{3}}),
	}
	batch, err := CollateNumericTensors(context.Background(), samples, []int64{10, 20}, []NumericFieldSpec{
		{Name: "x", DType: dtype.Float64, PadValue: -1},
	})
	if err != nil {
		t.Fatalf("CollateNumericTensors: %v", err)
	}
	defer batch.Close()
	if batch.Len() != 2 {
		t.Fatalf("Len = %d, want 2", batch.Len())
	}
	raw, ok := batch.Tensor("x")
	if !ok {
		t.Fatal("tensor x hilang")
	}
	if dims := tensorDims(t, raw); len(dims) != 2 || dims[0] != 2 || dims[1] != 2 {
		t.Fatalf("dims x = %v, want [2 2]", dims)
	}
	values, err := tensor.Read[float64](raw)
	if err != nil {
		t.Fatalf("Read x: %v", err)
	}
	if len(values) != 4 || values[0] != 1 || values[1] != 2 || values[2] != 3 || values[3] != -1 {
		t.Fatalf("values x = %v, want [1 2 3 -1]", values)
	}
	mask, ok := batch.Mask("x")
	if !ok {
		t.Fatal("mask x hilang")
	}
	maskValues, err := tensor.Read[int64](mask)
	if err != nil {
		t.Fatalf("Read mask: %v", err)
	}
	if len(maskValues) != 4 || maskValues[0] != 1 || maskValues[1] != 1 || maskValues[2] != 1 || maskValues[3] != 0 {
		t.Fatalf("mask = %v, want [1 1 1 0]", maskValues)
	}
	if batch.Lengths["x"][0] != 2 || batch.Lengths["x"][1] != 1 {
		t.Fatalf("Lengths = %v, want [2 1]", batch.Lengths["x"])
	}
	if batch.Indices[0] != 10 || batch.Indices[1] != 20 {
		t.Fatalf("Indices = %v, want [10 20] (posisi sumber lestari)", batch.Indices)
	}
}

func TestCollateNumericTensorsLeftPadTruncate(t *testing.T) {
	samples := []Sample{
		mustSample(t, map[string]any{"x": []float64{1, 2, 3}}),
		mustSample(t, map[string]any{"x": []float64{9}}),
	}
	batch, err := CollateNumericTensors(context.Background(), samples, []int64{0, 1}, []NumericFieldSpec{
		{Name: "x", DType: dtype.Float64, Padding: PaddingLeft, MaxLength: 2, Truncate: TruncateStart},
	})
	if err != nil {
		t.Fatalf("CollateNumericTensors: %v", err)
	}
	defer batch.Close()
	raw, _ := batch.Tensor("x")
	values, err := tensor.Read[float64](raw)
	if err != nil {
		t.Fatalf("Read x: %v", err)
	}
	if len(values) != 4 || values[0] != 2 || values[1] != 3 || values[2] != 0 || values[3] != 9 {
		t.Fatalf("values left-padded = %v, want [2 3 0 9]", values)
	}
	mask, _ := batch.Mask("x")
	maskValues, err := tensor.Read[int64](mask)
	if err != nil {
		t.Fatalf("Read mask: %v", err)
	}
	if maskValues[2] != 0 || maskValues[3] != 1 {
		t.Fatalf("mask baris kedua = %v, want [0 1]", maskValues)
	}
	if batch.Lengths["x"][0] != 2 {
		t.Fatalf("Lengths[0] = %d, want 2 setelah truncation", batch.Lengths["x"][0])
	}

	_, err = CollateNumericTensors(context.Background(), samples, []int64{0, 1}, []NumericFieldSpec{
		{Name: "x", DType: dtype.Float64, MaxLength: 2, Truncate: TruncateNone},
	})
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("TruncateNone pada sekuens panjang = %v, want ErrInvalidArgument", err)
	}
}

func TestCollateNumericTensorsDtypesAndEmpty(t *testing.T) {
	intBatch, err := CollateNumericTensors(context.Background(), []Sample{
		mustSample(t, map[string]any{"n": []int64{5}}),
		mustSample(t, map[string]any{"n": []int{6, 7}}),
	}, []int64{0, 1}, []NumericFieldSpec{{Name: "n", DType: dtype.Int64, PadValue: -100}})
	if err != nil {
		t.Fatalf("CollateNumericTensors int64: %v", err)
	}
	defer intBatch.Close()
	raw, _ := intBatch.Tensor("n")
	intValues, err := tensor.Read[int64](raw)
	if err != nil {
		t.Fatalf("Read int64: %v", err)
	}
	if len(intValues) != 4 || intValues[0] != 5 || intValues[1] != -100 || intValues[2] != 6 || intValues[3] != 7 {
		t.Fatalf("values int64 = %v, want [5 -100 6 7]", intValues)
	}

	f32Batch, err := CollateNumericTensors(context.Background(), []Sample{
		mustSample(t, map[string]any{"f": []float32{1.5}}),
	}, []int64{0}, []NumericFieldSpec{{Name: "f", DType: dtype.Float32}})
	if err != nil {
		t.Fatalf("CollateNumericTensors float32: %v", err)
	}
	defer f32Batch.Close()
	fraw, _ := f32Batch.Tensor("f")
	fvalues, err := tensor.Read[float32](fraw)
	if err != nil {
		t.Fatalf("Read float32: %v", err)
	}
	if len(fvalues) != 1 || fvalues[0] != 1.5 {
		t.Fatalf("values float32 = %v, want [1.5]", fvalues)
	}

	emptyBatch, err := CollateNumericTensors(context.Background(), []Sample{
		mustSample(t, map[string]any{"x": []float64{}}),
		mustSample(t, map[string]any{"x": []float64{1}}),
	}, []int64{0, 1}, []NumericFieldSpec{{Name: "x", DType: dtype.Float64}})
	if err != nil {
		t.Fatalf("CollateNumericTensors dengan sekuens kosong: %v", err)
	}
	defer emptyBatch.Close()
	if emptyBatch.Lengths["x"][0] != 0 || emptyBatch.Lengths["x"][1] != 1 {
		t.Fatalf("Lengths dengan kosong = %v, want [0 1]", emptyBatch.Lengths["x"])
	}
	emask, _ := emptyBatch.Mask("x")
	emaskValues, err := tensor.Read[int64](emask)
	if err != nil {
		t.Fatalf("Read mask kosong: %v", err)
	}
	if len(emaskValues) != 2 || emaskValues[0] != 0 || emaskValues[1] != 1 {
		t.Fatalf("mask dengan kosong = %v, want [0 1] (maxLen 1)", emaskValues)
	}
}

func TestCollateNumericTensorsErrors(t *testing.T) {
	good := []Sample{mustSample(t, map[string]any{"x": []float64{1}})}
	spec := []NumericFieldSpec{{Name: "x", DType: dtype.Float64}}
	cases := []struct {
		name    string
		samples []Sample
		indices []int64
		specs   []NumericFieldSpec
	}{
		{name: "samples kosong", samples: nil, indices: nil, specs: spec},
		{name: "indices tidak sejajar", samples: good, indices: []int64{1, 2}, specs: spec},
		{name: "spec kosong", samples: good, indices: []int64{0}, specs: nil},
		{name: "spec duplikat", samples: good, indices: []int64{0}, specs: []NumericFieldSpec{spec[0], spec[0]}},
		{name: "dtype tak didukung", samples: good, indices: []int64{0}, specs: []NumericFieldSpec{{Name: "x", DType: dtype.Int32}}},
		{name: "padding tak dikenal", samples: good, indices: []int64{0}, specs: []NumericFieldSpec{{Name: "x", DType: dtype.Float64, Padding: PaddingSide("middle")}}},
		{name: "field hilang", samples: []Sample{mustSample(t, map[string]any{"y": []float64{1}})}, indices: []int64{0}, specs: spec},
		{name: "tipe salah", samples: []Sample{mustSample(t, map[string]any{"x": "teks"})}, indices: []int64{0}, specs: spec},
		{name: "pad int64 non-integral", samples: good, indices: []int64{0}, specs: []NumericFieldSpec{{Name: "x", DType: dtype.Int64, PadValue: 0.5}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			batch, err := CollateNumericTensors(context.Background(), tc.samples, tc.indices, tc.specs)
			if batch != nil {
				_ = batch.Close()
				t.Fatalf("batch harus nil saat error")
			}
			if !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("error = %v, want ErrInvalidArgument", err)
			}
		})
	}
}

func TestCollateNumericTensorsAllEmptySequences(t *testing.T) {
	batch, err := CollateNumericTensors(context.Background(), []Sample{
		mustSample(t, map[string]any{"x": []float64{}}),
		mustSample(t, map[string]any{"x": []float64{}}),
	}, []int64{0, 1}, []NumericFieldSpec{{Name: "x", DType: dtype.Float64}})
	if err != nil {
		t.Fatalf("CollateNumericTensors all-empty: %v", err)
	}
	defer batch.Close()
	raw, _ := batch.Tensor("x")
	if dims := tensorDims(t, raw); len(dims) != 2 || dims[0] != 2 || dims[1] != 0 {
		t.Fatalf("dims all-empty = %v, want [2 0]", dims)
	}
	if batch.Lengths["x"][0] != 0 || batch.Lengths["x"][1] != 0 {
		t.Fatalf("Lengths all-empty = %v, want [0 0]", batch.Lengths["x"])
	}
}

func TestPackNumericTensors(t *testing.T) {
	samples := []Sample{
		mustSample(t, map[string]any{"x": []float64{1, 2}}),
		mustSample(t, map[string]any{"x": []float64{}}),
		mustSample(t, map[string]any{"x": []float64{3}}),
	}
	spec := []NumericFieldSpec{{Name: "x", DType: dtype.Float64}}
	packed, err := PackNumericTensors(context.Background(), samples, []int64{7, 8, 9}, spec, 0)
	if err != nil {
		t.Fatalf("PackNumericTensors: %v", err)
	}
	defer packed.Close()
	if packed.Len() != 3 {
		t.Fatalf("Len = %d, want 3", packed.Len())
	}
	raw, _ := packed.Tensors["x"]
	if dims := tensorDims(t, raw); len(dims) != 2 || dims[0] != 1 || dims[1] != 3 {
		t.Fatalf("dims packed = %v, want [1 3]", dims)
	}
	values, err := tensor.Read[float64](raw)
	if err != nil {
		t.Fatalf("Read packed: %v", err)
	}
	if len(values) != 3 || values[0] != 1 || values[1] != 2 || values[2] != 3 {
		t.Fatalf("values packed = %v, want [1 2 3]", values)
	}
	offsets, _ := packed.Offsets["x"]
	offsetValues, err := tensor.Read[int64](offsets)
	if err != nil {
		t.Fatalf("Read offsets: %v", err)
	}
	if len(offsetValues) != 4 || offsetValues[0] != 0 || offsetValues[1] != 2 || offsetValues[2] != 2 || offsetValues[3] != 3 {
		t.Fatalf("offsets = %v, want [0 2 2 3]", offsetValues)
	}
	positions, _ := packed.PositionIDs["x"]
	posValues, err := tensor.Read[int64](positions)
	if err != nil {
		t.Fatalf("Read positions: %v", err)
	}
	if len(posValues) != 3 || posValues[0] != 0 || posValues[1] != 1 || posValues[2] != 0 {
		t.Fatalf("positions = %v, want [0 1 0]", posValues)
	}
	if packed.Indices[1] != 8 {
		t.Fatalf("Indices packed = %v, want posisi sumber lestari", packed.Indices)
	}

	if _, err := PackNumericTensors(context.Background(), samples, []int64{7, 8, 9}, spec, 2); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("maxTotalLength terlampaui = %v, want ErrInvalidArgument", err)
	}
}

func TestCollateRaggedNumeric(t *testing.T) {
	samples := []Sample{
		mustSample(t, map[string]any{"x": []float64{1, 2}}),
		mustSample(t, map[string]any{"x": []float64{}}),
		mustSample(t, map[string]any{"x": []float32{3, 4, 5}}),
	}
	batch, err := CollateRaggedNumeric(context.Background(), samples, []int64{5, 6, 7}, []NumericFieldSpec{
		{Name: "x", DType: dtype.Float32},
	})
	if err != nil {
		t.Fatalf("CollateRaggedNumeric: %v", err)
	}
	built, ok := batch.Ragged["x"]
	if !ok {
		t.Fatal("ragged x hilang")
	}
	if len(built.Offsets) != 4 || built.Offsets[0] != 0 || built.Offsets[1] != 2 || built.Offsets[2] != 2 || built.Offsets[3] != 5 {
		t.Fatalf("offsets ragged = %v, want [0 2 2 5]", built.Offsets)
	}
	if len(built.Values) != 5 || built.Values[4] != 5 {
		t.Fatalf("values ragged = %v", built.Values)
	}
	lengths, err := built.Lengths()
	if err != nil || len(lengths) != 3 || lengths[1] != 0 {
		t.Fatalf("Lengths ragged = %v, %v", lengths, err)
	}
	if batch.Indices[2] != 7 {
		t.Fatalf("Indices ragged = %v", batch.Indices)
	}

	if _, err := CollateRaggedNumeric(context.Background(), samples, []int64{5, 6, 7}, []NumericFieldSpec{
		{Name: "x", DType: dtype.Int64},
	}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("ragged int64 = %v, want ErrInvalidArgument", err)
	}
}

func TestSampleIdentityPreservation(t *testing.T) {
	original := sampleWithFields(t, map[string]any{"x": []float64{1, 2}})
	withID, err := WithSampleID(original, "sample-7")
	if err != nil {
		t.Fatalf("WithSampleID: %v", err)
	}
	if _, ok := SampleID(original); ok {
		t.Fatal("sampel asal tidak boleh termutasi oleh WithSampleID")
	}
	if id, ok := SampleID(withID); !ok || id != "sample-7" {
		t.Fatalf("SampleID = %q, %v", id, ok)
	}
	if _, err := WithSampleID(original, "  "); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("id kosong = %v, want ErrInvalidArgument", err)
	}
	intID := sampleWithFields(t, map[string]any{"sample_id": int64(42)})
	if id, ok := SampleID(intID); !ok || id != "42" {
		t.Fatalf("SampleID int64 = %q, %v", id, ok)
	}
	wrongType := sampleWithFields(t, map[string]any{"sample_id": 1.5})
	if _, ok := SampleID(wrongType); ok {
		t.Fatal("SampleID bertipe float harus false")
	}

	// Identitas lestari melewati rantai transform.
	required, err := RequireFields("x")
	if err != nil {
		t.Fatalf("RequireFields: %v", err)
	}
	chain, err := NewTransformChain(required)
	if err != nil {
		t.Fatalf("NewTransformChain: %v", err)
	}
	transformed, err := chain.Apply(context.Background(), withID)
	if err != nil {
		t.Fatalf("chain Apply: %v", err)
	}
	if id, ok := SampleID(transformed); !ok || id != "sample-7" {
		t.Fatalf("SampleID setelah transform = %q, %v", id, ok)
	}
}
