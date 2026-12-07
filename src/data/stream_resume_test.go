package data

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestJSONLStreamPositionAndSkip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "stream.jsonl")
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
	defer source.Close()
	for want := 0; want < 2; want++ {
		sample, err := source.Next(context.Background())
		if err != nil {
			t.Fatalf("Next %d: %v", want, err)
		}
		if value, _ := sample.Value("id"); value != float64(want) {
			t.Fatalf("id = %v, want %d", value, want)
		}
	}
	position := source.StreamPosition()
	if position.RecordsEmitted != 2 {
		t.Fatalf("RecordsEmitted = %d, want 2", position.RecordsEmitted)
	}
	if position.Offset != source.ByteOffset() {
		t.Fatalf("Offset snapshot = %d, ByteOffset = %d", position.Offset, source.ByteOffset())
	}

	// Resume seekable: reopen + Seek ke snapshot melanjutkan tepat di rekaman berikutnya.
	if err := source.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	resumed, err := NewJSONLSource(path)
	if err != nil {
		t.Fatalf("NewJSONLSource resume: %v", err)
	}
	defer resumed.Close()
	if err := resumed.Seek(context.Background(), position.Offset); err != nil {
		t.Fatalf("Seek resume: %v", err)
	}
	if got := resumed.StreamPosition(); got.RecordsEmitted != -1 {
		t.Fatalf("RecordsEmitted setelah Seek = %d, want -1 (tidak diketahui)", got.RecordsEmitted)
	}
	sample, err := resumed.Next(context.Background())
	if err != nil {
		t.Fatalf("Next setelah resume: %v", err)
	}
	if value, _ := sample.Value("id"); value != float64(2) {
		t.Fatalf("id setelah resume = %v, want 2 (at-least-once dari snapshot)", value)
	}

	// SkipSamples untuk sumber non-seekable (reader): lewati 2, lanjutkan berikutnya.
	readerSource := NewJSONLSourceFromReader(strings.NewReader(content.String()))
	defer readerSource.Close()
	if err := SkipSamples(context.Background(), readerSource, 2); err != nil {
		t.Fatalf("SkipSamples: %v", err)
	}
	skipped, err := readerSource.Next(context.Background())
	if err != nil {
		t.Fatalf("Next setelah skip: %v", err)
	}
	if value, _ := skipped.Value("id"); value != float64(2) {
		t.Fatalf("id setelah skip = %v, want 2", value)
	}
	if err := SkipSamples(context.Background(), readerSource, 99); !errors.Is(err, io.EOF) {
		t.Fatalf("SkipSamples melewati EOF = %v, want io.EOF", err)
	}
	if err := SkipSamples(context.Background(), readerSource, -1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("SkipSamples negatif = %v, want ErrInvalidArgument", err)
	}
	if err := SkipSamples(context.Background(), nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("SkipSamples source nil = %v, want ErrInvalidArgument", err)
	}
}
