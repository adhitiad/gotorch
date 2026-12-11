package data

import (
	"context"
	"errors"
	"io"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestCSVSourceBasic(t *testing.T) {
	path := writeTempFile(t, "test.csv", "id,name\n1,a\n2,b\n3,c\n")
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()

	wantNames := []string{"a", "b", "c"}
	wantIDs := []string{"1", "2", "3"}
	for i := 0; i < len(wantNames); i++ {
		sample, err := source.Next(context.Background())
		if err != nil {
			t.Fatalf("Next(%d): %v", i, err)
		}
		name, ok := sample.Value("name")
		if !ok || name != wantNames[i] {
			t.Fatalf("name = %v, ok = %v, want %v", name, ok, wantNames[i])
		}
		id, ok := sample.Value("id")
		if !ok {
			t.Fatal("missing id field")
		}
		if id != wantIDs[i] {
			t.Fatalf("id = %v, want %s", id, wantIDs[i])
		}
	}
	if _, err := source.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next after end = %v, want io.EOF", err)
	}
}

func TestCSVSourceQuotedFields(t *testing.T) {
	path := writeTempFile(t, "quoted.csv", `name,note
"hello","world with ""quotes"""
a,b
`)
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()

	sample, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	note, ok := sample.Value("note")
	if !ok || note != `world with "quotes"` {
		t.Fatalf("note = %v, ok = %v, want %v", note, ok, `world with "quotes"`)
	}
}

func TestCSVSourceEmptyHeader(t *testing.T) {
	path := writeTempFile(t, "bad.csv", ",name\n1,a\n")
	_, err := NewCSVSource(path)
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty header accepted: %v", err)
	}
}

func TestCSVSourceNilReceiver(t *testing.T) {
	var nilSource *CSVSource
	if _, err := nilSource.Next(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Next accepted: %v", err)
	}
	if err := nilSource.Close(); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("nil Close accepted: %v", err)
	}
}

func TestCSVSourceNilContext(t *testing.T) {
	source, err := NewCSVSource(writeTempFile(t, "x.csv", "a\n1\n"))
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := source.Next(nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context accepted: %v", err)
	}
}

func TestCSVSourceCanceledContext(t *testing.T) {
	source, err := NewCSVSource(writeTempFile(t, "x.csv", "a\n1\n"))
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := source.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled context accepted: %v", err)
	}
}

func TestCSVSourceClosed(t *testing.T) {
	path := writeTempFile(t, "x.csv", "a\n1\n")
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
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

func TestCSVSourceEmptyFile(t *testing.T) {
	path := writeTempFile(t, "empty.csv", "")
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()
	if _, err := source.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next on empty file = %v, want io.EOF", err)
	}
}

func TestCSVSourceHeaderOnly(t *testing.T) {
	path := writeTempFile(t, "header.csv", "id,name\n")
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()
	if _, err := source.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next on header-only file = %v, want io.EOF", err)
	}
}

func TestCSVSourceMissingColumns(t *testing.T) {
	path := writeTempFile(t, "short.csv", "a,b,c\n1,2\n")
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
	}
	defer source.Close()

	sample, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	c, ok := sample.Value("c")
	if !ok || c != "" {
		t.Fatalf("missing column c = %v, ok = %v, want empty string", c, ok)
	}
}

func TestCSVSourceIntegrationWithDataset(t *testing.T) {
	path := writeTempFile(t, "integ.csv", "id,text\n1,one\n2,two\n")
	source, err := NewCSVSource(path)
	if err != nil {
		t.Fatalf("NewCSVSource: %v", err)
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
	sample, err := dataset.At(context.Background(), 0)
	if err != nil {
		t.Fatalf("At(0): %v", err)
	}
	text, _ := sample.Value("text")
	if text != "one" {
		t.Fatalf("text = %v, want one", text)
	}
}
