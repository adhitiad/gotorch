package data

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("writeTempFile(%q): %v", path, err)
	}
	return path
}

func TestJSONLSourceBasic(t *testing.T) {
	path := writeTempFile(t, "test.jsonl", `{"id":1,"name":"a"}
{"id":2,"name":"b"}
{"id":3,"name":"c"}
`)
	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()

	want := []string{"a", "b", "c"}
	for i := 0; i < len(want); i++ {
		sample, err := source.Next(context.Background())
		if err != nil {
			t.Fatalf("Next(%d): %v", i, err)
		}
		name, ok := sample.Value("name")
		if !ok || name != want[i] {
			t.Fatalf("name = %v, ok = %v, want %v", name, ok, want[i])
		}
		id, ok := sample.Value("id")
		if !ok {
			t.Fatal("missing id field")
		}
		if id != float64(i+1) {
			t.Fatalf("id = %v, want %d", id, i+1)
		}
	}
	if _, err := source.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next after end = %v, want io.EOF", err)
	}
}

func TestJSONLSourceEmptyLines(t *testing.T) {
	path := writeTempFile(t, "empty.jsonl", `{"id":1}

{"id":2}

`)
	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()

	s1, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next(1): %v", err)
	}
	id1, _ := s1.Value("id")
	if id1 != float64(1) {
		t.Fatalf("id1 = %v, want 1", id1)
	}
	s2, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next(2): %v", err)
	}
	id2, _ := s2.Value("id")
	if id2 != float64(2) {
		t.Fatalf("id2 = %v, want 2", id2)
	}
	if _, err := source.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next after end = %v, want io.EOF", err)
	}
}

func TestJSONLSourceMalformedJSON(t *testing.T) {
	path := writeTempFile(t, "bad.jsonl", `{"id":1}
not json
{"id":3}
`)
	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()

	if _, err := source.Next(context.Background()); err != nil {
		t.Fatalf("Next(1): %v", err)
	}
	if _, err := source.Next(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("malformed line accepted: %v", err)
	}
}

func TestJSONLSourceNilReceiver(t *testing.T) {
	var nilSource *JSONLSource
	if _, err := nilSource.Next(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Next accepted: %v", err)
	}
	if err := nilSource.Close(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Close accepted: %v", err)
	}
}

func TestJSONLSourceNilContext(t *testing.T) {
	source, err := NewJSONLSource(writeTempFile(t, "x.jsonl", `{"a":1}`))
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := source.Next(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context accepted: %v", err)
	}
}

func TestJSONLSourceCanceledContext(t *testing.T) {
	source, err := NewJSONLSource(writeTempFile(t, "x.jsonl", `{"a":1}`))
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := source.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled context accepted: %v", err)
	}
}

func TestJSONLSourceClosed(t *testing.T) {
	path := writeTempFile(t, "x.jsonl", `{"a":1}`)
	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	if err := source.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := source.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := source.Next(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Next after Close accepted: %v", err)
	}
}

func TestJSONLSourceEmptyFile(t *testing.T) {
	path := writeTempFile(t, "empty.jsonl", "")
	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()
	if _, err := source.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next on empty file = %v, want io.EOF", err)
	}
}

func TestJSONLSourceIntegrationWithDataset(t *testing.T) {
	path := writeTempFile(t, "integ.jsonl", `{"id":1,"text":"one"}
{"id":2,"text":"two"}
`)
	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	defer source.Close()

	dataset, err := NewSourceDataset(context.Background(), source, 10)
	if err != nil {
		t.Fatalf("NewSourceDataset: %v", err)
	}
	defer dataset.Close()
	if dataset.Len() != 2 {
		t.Fatalf("Len = %d, want 2", dataset.Len())
	}
	sample, err := dataset.At(context.Background(), 1)
	if err != nil {
		t.Fatalf("At(1): %v", err)
	}
	text, _ := sample.Value("text")
	if text != "two" {
		t.Fatalf("text = %v, want two", text)
	}
}
