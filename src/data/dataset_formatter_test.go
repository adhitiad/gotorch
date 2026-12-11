package data

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestDatasetFormatterNewAndFields(t *testing.T) {
	formatter, err := NewDatasetFormatter([]string{"id", "name", "value"}, []string{"id", "name"})
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}
	if !reflect.DeepEqual(formatter.Fields(), []string{"id", "name", "value"}) {
		t.Fatalf("Fields = %v", formatter.Fields())
	}
	if !reflect.DeepEqual(formatter.Required(), []string{"id", "name"}) {
		t.Fatalf("Required = %v", formatter.Required())
	}
}

func TestDatasetFormatterValidation(t *testing.T) {
	if _, err := NewDatasetFormatter(nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty fields accepted: %v", err)
	}
	if _, err := NewDatasetFormatter([]string{""}, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty field name accepted: %v", err)
	}
	if _, err := NewDatasetFormatter([]string{"a"}, []string{"b"}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("required field not in fields accepted: %v", err)
	}
	if _, err := NewDatasetFormatter([]string{"a"}, []string{""}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty required field accepted: %v", err)
	}

	var nilFormatter *DatasetFormatter
	if nilFormatter.Fields() != nil {
		t.Fatal("nil Fields should be nil")
	}
	if nilFormatter.Required() != nil {
		t.Fatal("nil Required should be nil")
	}
}

func TestDatasetFormatterFormat(t *testing.T) {
	formatter, err := NewDatasetFormatter([]string{"id", "name", "value"}, []string{"id"})
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}

	sample, err := NewSample(map[string]any{
		"id":    int64(1),
		"name":  "test",
		"value": float64(3.14),
		"extra": "ignored",
	})
	if err != nil {
		t.Fatalf("NewSample: %v", err)
	}

	formatted, err := formatter.Format(context.Background(), sample)
	if err != nil {
		t.Fatalf("Format: %v", err)
	}
	if formatted == nil {
		t.Fatal("Format returned nil")
	}
	if formatted.Len() != 3 {
		t.Fatalf("Len = %d, want 3", formatted.Len())
	}
	if !reflect.DeepEqual(formatted.Names(), []string{"id", "name", "value"}) {
		t.Fatalf("formatted names = %v", formatted.Names())
	}
	id, ok := formatted.Value("id")
	if !ok || id != int64(1) {
		t.Fatalf("id = %v, ok = %v", id, ok)
	}
	name, _ := formatted.Value("name")
	if name != "test" {
		t.Fatalf("name = %v", name)
	}
	value, _ := formatted.Value("value")
	if value != float64(3.14) {
		t.Fatalf("value = %v", value)
	}
	// Field extra harus diabaikan.
	if _, ok := formatted.Value("extra"); ok {
		t.Fatal("extra field should be dropped")
	}
}

func TestDatasetFormatterMissingRequired(t *testing.T) {
	formatter, err := NewDatasetFormatter([]string{"id", "name"}, []string{"id", "name"})
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}

	sample, err := NewSample(map[string]any{"id": int64(1)})
	if err != nil {
		t.Fatalf("NewSample: %v", err)
	}
	if _, err := formatter.Format(context.Background(), sample); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("missing required field accepted: %v", err)
	}
}

func TestDatasetFormatterOptionalFieldMissing(t *testing.T) {
	formatter, err := NewDatasetFormatter([]string{"id", "name", "value"}, []string{"id"})
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}

	sample, err := NewSample(map[string]any{"id": int64(1)})
	if err != nil {
		t.Fatalf("NewSample: %v", err)
	}
	formatted, err := formatter.Format(context.Background(), sample)
	if err != nil {
		t.Fatalf("Format: %v", err)
	}
	if _, ok := formatted.Value("name"); ok {
		t.Fatal("optional missing field should be dropped")
	}
	if _, ok := formatted.Value("value"); ok {
		t.Fatal("optional missing field should be dropped")
	}
	id, _ := formatted.Value("id")
	if id != int64(1) {
		t.Fatalf("id = %v", id)
	}
}

func TestDatasetFormatterNilReceiver(t *testing.T) {
	var nilFormatter *DatasetFormatter
	if _, err := nilFormatter.Format(context.Background(), Sample{}); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Format accepted: %v", err)
	}
	if nilFormatter.Fields() != nil {
		t.Fatal("nil Fields should be nil")
	}
	if nilFormatter.Required() != nil {
		t.Fatal("nil Required should be nil")
	}
}

func TestDatasetFormatterRegisterField(t *testing.T) {
	formatter, err := NewDatasetFormatter([]string{"id", "name"}, []string{"id"})
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}
	if err := formatter.RegisterTextField("name"); err != nil {
		t.Fatalf("RegisterTextField: %v", err)
	}
	if err := formatter.RegisterNumericField("id"); err != nil {
		t.Fatalf("RegisterNumericField: %v", err)
	}
	if err := formatter.RegisterTextField("nonexistent"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nonexistent field accepted: %v", err)
	}
	if err := formatter.RegisterTextField(""); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty field name accepted: %v", err)
	}

	var nilFormatter *DatasetFormatter
	if err := nilFormatter.RegisterTextField("name"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil RegisterTextField accepted: %v", err)
	}
}

func TestFormatDataset(t *testing.T) {
	dataset := &sliceDataset{
		samples: []Sample{
			mustSample(t, map[string]any{"id": int64(1), "name": "a", "value": float64(1.0)}),
			mustSample(t, map[string]any{"id": int64(2), "name": "b", "value": float64(2.0)}),
			mustSample(t, map[string]any{"id": int64(3), "name": "c", "value": float64(3.0)}),
		},
	}
	formatter, err := NewDatasetFormatter([]string{"id", "name"}, []string{"id"})
	if err != nil {
		t.Fatalf("NewDatasetFormatter: %v", err)
	}

	formatted, err := FormatDataset(context.Background(), dataset, formatter)
	if err != nil {
		t.Fatalf("FormatDataset: %v", err)
	}
	if len(formatted) != 3 {
		t.Fatalf("len = %d, want 3", len(formatted))
	}
	for i, sample := range formatted {
		id, _ := sample.Value("id")
		if id != int64(i+1) {
			t.Fatalf("id = %v, want %d", id, i+1)
		}
		name, _ := sample.Value("name")
		if name != string(rune('a'+i)) {
			t.Fatalf("name = %v", name)
		}
		// Field value harus diabaikan.
		if _, ok := sample.Value("value"); ok {
			t.Fatal("value field should be dropped")
		}
	}
}

func TestFormatDatasetNilReceiver(t *testing.T) {
	if _, err := FormatDataset(context.Background(), nil, nil); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil dataset accepted: %v", err)
	}
	var nilFormatter *DatasetFormatter
	if _, err := FormatDataset(context.Background(), &sliceDataset{}, nilFormatter); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil formatter accepted: %v", err)
	}
}

func TestFormatDatasetNilContext(t *testing.T) {
	formatter, _ := NewDatasetFormatter([]string{"id"}, []string{"id"})
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := FormatDataset(nil, &sliceDataset{}, formatter); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context accepted: %v", err)
	}
}
