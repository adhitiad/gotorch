package data

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestJSONLSourceHardening(t *testing.T) {
	readOne := func(t *testing.T, content string) error {
		t.Helper()
		source := NewJSONLSourceFromReader(strings.NewReader(content))
		defer source.Close()
		_, err := source.Next(context.Background())
		return err
	}

	t.Run("baris melebihi batas", func(t *testing.T) {
		line := `{"a":"` + strings.Repeat("x", maxJSONLLineBytes) + `"}`
		if err := readOne(t, line+"\n"); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("baris raksasa = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("nesting terlalu dalam", func(t *testing.T) {
		line := `{"a":` + strings.Repeat("[", 40) + "1" + strings.Repeat("]", 40) + "}\n"
		err := readOne(t, line)
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "depth") {
			t.Fatalf("nesting dalam = %v", err)
		}
	})
	t.Run("node terlalu banyak", func(t *testing.T) {
		line := `{"a":[` + strings.Repeat("0,", maxJSONLNodes) + "0]}\n"
		err := readOne(t, line)
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "nodes") {
			t.Fatalf("node berlebih = %v", err)
		}
	})
	t.Run("utf8 tidak valid", func(t *testing.T) {
		line := string([]byte{'{', '"', 'a', '"', ':', '"', 0xff, '"', '}', '\n'})
		err := readOne(t, line)
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "UTF-8") {
			t.Fatalf("utf8 tidak valid = %v", err)
		}
	})
	t.Run("string bersarang terlalu besar", func(t *testing.T) {
		line := `{"a":["` + strings.Repeat("y", maxJSONLFieldBytes+1) + `"]}` + "\n"
		err := readOne(t, line)
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("string bersarang raksasa = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("rekaman valid bersarang lulus", func(t *testing.T) {
		source := NewJSONLSourceFromReader(strings.NewReader("{\"a\":[1,{\"b\":\"x\"}],\"c\":true}\n"))
		defer source.Close()
		sample, err := source.Next(context.Background())
		if err != nil {
			t.Fatalf("Next valid: %v", err)
		}
		value, ok := sample.Value("a")
		if !ok || value == nil {
			t.Fatalf("field a hilang: %v", sample.Names())
		}
	})
}

func TestCSVSourceHardening(t *testing.T) {
	t.Run("field tidak valid utf8", func(t *testing.T) {
		content := "a,b\n" + string([]byte{0xff, ',', 'x', '\n'})
		source, err := NewCSVSourceFromReader(strings.NewReader(content))
		if err != nil {
			t.Fatalf("NewCSVSourceFromReader: %v", err)
		}
		defer source.Close()
		if _, err := source.Next(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("field utf8 tidak valid = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("rekaman melebihi batas total", func(t *testing.T) {
		field := strings.Repeat("x", 900*1024)
		content := "a,b,c,d,e\n" + strings.Join([]string{field, field, field, field, field}, ",") + "\n"
		source, err := NewCSVSourceFromReader(strings.NewReader(content))
		if err != nil {
			t.Fatalf("NewCSVSourceFromReader: %v", err)
		}
		defer source.Close()
		_, err = source.Next(context.Background())
		if !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "record limit") {
			t.Fatalf("rekaman raksasa = %v", err)
		}
	})
	t.Run("header tidak valid utf8", func(t *testing.T) {
		content := string([]byte{0xff}) + ",b\n1,2\n"
		if _, err := NewCSVSourceFromReader(strings.NewReader(content)); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("header utf8 tidak valid = %v, want ErrInvalidArgument", err)
		}
	})
}

func TestSourceWritersRoundTrip(t *testing.T) {
	samples := []Sample{
		mustSample(t, map[string]any{"id": float64(1), "name": "alpha"}),
		mustSample(t, map[string]any{"id": float64(2), "name": "b,eta"}),
	}

	var jsonBuf bytes.Buffer
	count, err := WriteJSONL(&jsonBuf, samples)
	if err != nil || count != 2 {
		t.Fatalf("WriteJSONL = %d, %v", count, err)
	}
	source := NewJSONLSourceFromReader(&jsonBuf)
	defer source.Close()
	first, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next hasil WriteJSONL: %v", err)
	}
	if value, _ := first.Value("name"); value != "alpha" {
		t.Fatalf("name hasil round-trip = %v", value)
	}
	second, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("Next kedua hasil WriteJSONL: %v", err)
	}
	if value, _ := second.Value("id"); value != float64(2) {
		t.Fatalf("id hasil round-trip = %v (%T)", value, value)
	}

	var csvBuf bytes.Buffer
	count, err = WriteCSV(&csvBuf, []string{"id", "name", "missing"}, samples)
	if err != nil || count != 2 {
		t.Fatalf("WriteCSV = %d, %v", count, err)
	}
	csvSource, err := NewCSVSourceFromReader(&csvBuf)
	if err != nil {
		t.Fatalf("NewCSVSourceFromReader hasil WriteCSV: %v", err)
	}
	defer csvSource.Close()
	row, err := csvSource.Next(context.Background())
	if err != nil {
		t.Fatalf("Next hasil WriteCSV: %v", err)
	}
	if value, _ := row.Value("id"); value != "1" {
		t.Fatalf("id CSV = %v", value)
	}
	row2, err := csvSource.Next(context.Background())
	if err != nil {
		t.Fatalf("Next kedua hasil WriteCSV: %v", err)
	}
	if value, _ := row2.Value("name"); value != "b,eta" {
		t.Fatalf("name CSV dengan koma = %v", value)
	}
	if value, _ := row2.Value("missing"); value != "" {
		t.Fatalf("field hilang harus kolom kosong, got %v", value)
	}

	if _, err := WriteJSONL(nil, samples); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("WriteJSONL writer nil = %v", err)
	}
	if _, err := WriteCSV(&bytes.Buffer{}, nil, samples); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("WriteCSV fields kosong = %v", err)
	}
}

func TestJSONLSourceSeekResume(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "data.jsonl")
	var content strings.Builder
	for i := 0; i < 5; i++ {
		content.WriteString(`{"id":` + string(rune('0'+i)) + "}\n")
	}
	if err := os.WriteFile(path, []byte(content.String()), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	source, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource: %v", err)
	}
	for want := 0; want < 2; want++ {
		sample, err := source.Next(context.Background())
		if err != nil {
			t.Fatalf("Next %d: %v", want, err)
		}
		if value, _ := sample.Value("id"); value != float64(want) {
			t.Fatalf("id = %v, want %d", value, want)
		}
	}
	offset := source.ByteOffset()
	lines := strings.SplitAfter(content.String(), "\n")
	wantOffset := int64(len(lines[0]) + len(lines[1]))
	if offset != wantOffset {
		t.Fatalf("ByteOffset = %d, want %d", offset, wantOffset)
	}
	if err := source.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	resumed, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource resume: %v", err)
	}
	defer resumed.Close()
	if err := resumed.Seek(context.Background(), offset); err != nil {
		t.Fatalf("Seek: %v", err)
	}
	if resumed.ByteOffset() != offset {
		t.Fatalf("ByteOffset setelah Seek = %d, want %d", resumed.ByteOffset(), offset)
	}
	for want := 2; want < 5; want++ {
		sample, err := resumed.Next(context.Background())
		if err != nil {
			t.Fatalf("Next resume %d: %v", want, err)
		}
		if value, _ := sample.Value("id"); value != float64(want) {
			t.Fatalf("id resume = %v, want %d", value, want)
		}
	}
	if _, err := resumed.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next setelah akhir resume = %v, want EOF", err)
	}

	readerSource := NewJSONLSourceFromReader(strings.NewReader(content.String()))
	defer readerSource.Close()
	if err := readerSource.Seek(context.Background(), 0); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Seek pada reader source = %v, want ErrUnsupportedOperation", err)
	}
	if err := resumed.Seek(context.Background(), -1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Seek negatif = %v, want ErrInvalidArgument", err)
	}
}
