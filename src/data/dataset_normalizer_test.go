package data

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestNormalizationMethod(t *testing.T) {
	if MinMax.IsValid() != true || ZScore.IsValid() != true || None.IsValid() != true {
		t.Fatal("known methods should be valid")
	}
	if NormalizationMethod("unknown").IsValid() != false {
		t.Fatal("unknown method should be invalid")
	}
}

func TestTextNormalization(t *testing.T) {
	if LowerCase.IsValid() != true || TrimSpaces.IsValid() != true || CollapseWhitespace.IsValid() != true {
		t.Fatal("known text ops should be valid")
	}
	if TextNormalization("unknown").IsValid() != false {
		t.Fatal("unknown text op should be invalid")
	}
}

func TestNewDatasetNormalizer(t *testing.T) {
	normalizer, err := NewDatasetNormalizer(MinMax, []TextNormalization{LowerCase, TrimSpaces})
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}
	if normalizer.Method() != MinMax {
		t.Fatalf("Method = %v, want MinMax", normalizer.Method())
	}
	if !reflectDeepEqual(normalizer.TextOps(), []TextNormalization{LowerCase, TrimSpaces}) {
		t.Fatalf("TextOps = %v", normalizer.TextOps())
	}
	if _, err := NewDatasetNormalizer(NormalizationMethod("bad"), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad method accepted: %v", err)
	}
	if _, err := NewDatasetNormalizer(MinMax, []TextNormalization{TextNormalization("bad")}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad text op accepted: %v", err)
	}

	var nilNormalizer *DatasetNormalizer
	if nilNormalizer.Method() != None {
		t.Fatal("nil Method should be None")
	}
	if nilNormalizer.TextOps() != nil {
		t.Fatal("nil TextOps should be nil")
	}
	if nilNormalizer.Fields() != nil {
		t.Fatal("nil Fields should be nil")
	}
	if nilNormalizer.Stats() != nil {
		t.Fatal("nil Stats should be nil")
	}
}

func reflectDeepEqual(a, b []TextNormalization) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestDatasetNormalizerMinMax(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": float64(1), "y": float64(10)}),
			mustSample(t, map[string]any{"x": float64(2), "y": float64(20)}),
			mustSample(t, map[string]any{"x": float64(3), "y": float64(30)}),
		},
	}
	normalizer, err := NewDatasetNormalizer(MinMax, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	if len(normalized) != 3 {
		t.Fatalf("len = %d, want 3", len(normalized))
	}

	// x: 1->0, 2->0.5, 3->1
	x0, _ := normalized[0].Value("x")
	x1, _ := normalized[1].Value("x")
	x2, _ := normalized[2].Value("x")
	if x0 != 0.0 || x1 != 0.5 || x2 != 1.0 {
		t.Fatalf("x normalized = %v, %v, %v, want 0, 0.5, 1", x0, x1, x2)
	}
	// y: 10->0, 20->0.5, 30->1
	y0, _ := normalized[0].Value("y")
	y1, _ := normalized[1].Value("y")
	y2, _ := normalized[2].Value("y")
	if y0 != 0.0 || y1 != 0.5 || y2 != 1.0 {
		t.Fatalf("y normalized = %v, %v, %v, want 0, 0.5, 1", y0, y1, y2)
	}

	stats := normalizer.Stats()
	xStat, ok := stats["x"]
	if !ok {
		t.Fatal("missing x stat")
	}
	if xStat.min != 1.0 || xStat.max != 3.0 || xStat.mean != 2.0 || xStat.count != 3 {
		t.Fatalf("x stat = %+v", xStat)
	}
}

func TestDatasetNormalizerZScore(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": float64(1)}),
			mustSample(t, map[string]any{"x": float64(2)}),
			mustSample(t, map[string]any{"x": float64(3)}),
		},
	}
	normalizer, err := NewDatasetNormalizer(ZScore, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	x0, _ := normalized[0].Value("x")
	x1, _ := normalized[1].Value("x")
	x2, _ := normalized[2].Value("x")
	// mean = 2, std = sqrt(2/3) ≈ 0.816
	if math.Abs(x0.(float64)-(-1.22474487139)) > 0.001 {
		t.Fatalf("x0 = %v", x0)
	}
	if x1.(float64) != 0.0 {
		t.Fatalf("x1 = %v, want 0", x1)
	}
	if math.Abs(x2.(float64)-1.22474487139) > 0.001 {
		t.Fatalf("x2 = %v", x2)
	}
}

func TestDatasetNormalizerNone(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": float64(5)}),
		},
	}
	normalizer, err := NewDatasetNormalizer(None, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	x, _ := normalized[0].Value("x")
	if x != float64(5) {
		t.Fatalf("x = %v, want 5", x)
	}
}

func TestDatasetNormalizerText(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"name": "  HELLO  World  "}),
			mustSample(t, map[string]any{"name": "  Foo   Bar  "}),
		},
	}
	normalizer, err := NewDatasetNormalizer(None, []TextNormalization{LowerCase, TrimSpaces, CollapseWhitespace})
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	name0, _ := normalized[0].Value("name")
	name1, _ := normalized[1].Value("name")
	if name0 != "hello world" {
		t.Fatalf("name0 = %v, want hello world", name0)
	}
	if name1 != "foo bar" {
		t.Fatalf("name1 = %v, want foo bar", name1)
	}
}

func TestDatasetNormalizerMixedTypes(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"id": int64(1), "score": float64(10), "name": "Alice"}),
			mustSample(t, map[string]any{"id": int64(2), "score": float64(20), "name": "Bob"}),
		},
	}
	normalizer, err := NewDatasetNormalizer(MinMax, []TextNormalization{LowerCase})
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	score0, _ := normalized[0].Value("score")
	score1, _ := normalized[1].Value("score")
	if score0 != 0.0 || score1 != 1.0 {
		t.Fatalf("score = %v, %v, want 0, 1", score0, score1)
	}
	name0, _ := normalized[0].Value("name")
	name1, _ := normalized[1].Value("name")
	if name0 != "alice" || name1 != "bob" {
		t.Fatalf("name = %v, %v, want alice, bob", name0, name1)
	}
	// id juga adalah kolom numerik, jadi akan dinormalisasi min-max (1->0, 2->1)
	id0, _ := normalized[0].Value("id")
	id1, _ := normalized[1].Value("id")
	if id0 != 0.0 || id1 != 1.0 {
		t.Fatalf("id normalized = %v, %v, want 0, 1", id0, id1)
	}
}

func TestDatasetNormalizerSingleValue(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": float64(5)}),
		},
	}
	normalizer, err := NewDatasetNormalizer(MinMax, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	x, _ := normalized[0].Value("x")
	if x != 0.0 {
		t.Fatalf("x = %v, want 0 (single value minmax)", x)
	}
}

func TestDatasetNormalizerEmptyDataset(t *testing.T) {
	dataset := &sliceDataset{}
	normalizer, err := NewDatasetNormalizer(MinMax, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	if len(normalized) != 0 {
		t.Fatalf("len = %d, want 0", len(normalized))
	}
	if len(normalizer.Fields()) != 0 {
		t.Fatalf("Fields = %v, want empty", normalizer.Fields())
	}
}

func TestDatasetNormalizerValidation(t *testing.T) {
	normalizer, err := NewDatasetNormalizer(MinMax, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": float64(1)}),
		},
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := normalizer.NormalizeDataset(nil, dataset); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context accepted: %v", err)
	}

	var nilNormalizer *DatasetNormalizer
	if _, err := nilNormalizer.NormalizeDataset(context.Background(), dataset); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil normalizer accepted: %v", err)
	}
	if _, err := normalizer.NormalizeDataset(context.Background(), nil); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil dataset accepted: %v", err)
	}
}

func TestDatasetNormalizerStats(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": float64(1), "y": float64(2)}),
			mustSample(t, map[string]any{"x": float64(3), "y": float64(4)}),
		},
	}
	normalizer, err := NewDatasetNormalizer(MinMax, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	_, err = normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	stats := normalizer.Stats()
	if len(stats) != 2 {
		t.Fatalf("len(stats) = %d, want 2", len(stats))
	}
	xStat, ok := stats["x"]
	if !ok {
		t.Fatal("missing x stat")
	}
	if xStat.min != 1.0 || xStat.max != 3.0 || xStat.count != 2 {
		t.Fatalf("x stat = %+v", xStat)
	}
	yStat, ok := stats["y"]
	if !ok {
		t.Fatal("missing y stat")
	}
	if yStat.min != 2.0 || yStat.max != 4.0 || yStat.count != 2 {
		t.Fatalf("y stat = %+v", yStat)
	}
}

func TestDatasetNormalizerIntegerAndStringNumbers(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"x": int64(1)}),
			mustSample(t, map[string]any{"x": int64(3)}),
			mustSample(t, map[string]any{"x": "2"}),
		},
	}
	normalizer, err := NewDatasetNormalizer(MinMax, nil)
	if err != nil {
		t.Fatalf("NewDatasetNormalizer: %v", err)
	}

	normalized, err := normalizer.NormalizeDataset(context.Background(), dataset)
	if err != nil {
		t.Fatalf("NormalizeDataset: %v", err)
	}
	x0, _ := normalized[0].Value("x")
	x1, _ := normalized[1].Value("x")
	x2, _ := normalized[2].Value("x")
	if x0 != 0.0 || x1 != 1.0 || x2 != 0.5 {
		t.Fatalf("x = %v, %v, %v, want 0, 1, 0.5", x0, x1, x2)
	}
}
