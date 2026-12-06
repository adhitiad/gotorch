package data

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func gzipPayload(t *testing.T, payload string) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	writer := gzip.NewWriter(&buf)
	if _, err := writer.Write([]byte(payload)); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	return &buf
}

func TestCompressedReaderGzipJSONL(t *testing.T) {
	payload := "{\"id\":1}\n{\"id\":2}\n"
	reader, err := NewCompressedReader(gzipPayload(t, payload), CompressedReaderOptions{Format: CompressionGzip})
	if err != nil {
		t.Fatalf("NewCompressedReader: %v", err)
	}
	source := NewJSONLSourceFromReader(reader)
	defer source.Close()
	defer reader.Close()
	for want := float64(1); want <= 2; want++ {
		sample, err := source.Next(context.Background())
		if err != nil {
			t.Fatalf("Next id=%v: %v", want, err)
		}
		if value, _ := sample.Value("id"); value != want {
			t.Fatalf("id = %v, want %v", value, want)
		}
	}
}

func TestCompressedReaderExpansionLimit(t *testing.T) {
	// Payload sangat kompresibel: baris valid yang sama berulang.
	payload := strings.Repeat("{\"id\":1,\"pad\":\""+"xxxxxxxx"+"\"}\n", 2000)
	reader, err := NewCompressedReader(gzipPayload(t, payload), CompressedReaderOptions{
		Format:               CompressionGzip,
		MaxDecompressedBytes: 10 * 1024,
	})
	if err != nil {
		t.Fatalf("NewCompressedReader: %v", err)
	}
	defer reader.Close()
	source := NewJSONLSourceFromReader(reader)
	defer source.Close()
	var failure error
	for i := 0; i < 5000 && failure == nil; i++ {
		_, err := source.Next(context.Background())
		failure = err
	}
	if !errors.Is(failure, errs.ErrInvalidArgument) || !strings.Contains(failure.Error(), "exceeds limit") {
		t.Fatalf("error expansion = %v, want batas decompressed terlampaui", failure)
	}
}

func TestCompressedReaderValidation(t *testing.T) {
	if _, err := NewCompressedReader(strings.NewReader("x"), CompressedReaderOptions{Format: CompressionFormat("zip")}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("format tak dikenal = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewCompressedReader(strings.NewReader("x"), CompressedReaderOptions{Format: CompressionGzip, MaxDecompressedBytes: -1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("batas negatif = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewCompressedReader(strings.NewReader("bukan gzip"), CompressedReaderOptions{Format: CompressionGzip}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("stream gzip rusak = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewCompressedReader(nil, CompressedReaderOptions{Format: CompressionNone}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("reader nil = %v, want ErrInvalidArgument", err)
	}
	// CompressionNone tetap dibatasi total byte.
	reader, err := NewCompressedReader(strings.NewReader(strings.Repeat("a", 100)), CompressedReaderOptions{
		Format:               CompressionNone,
		MaxDecompressedBytes: 10,
	})
	if err != nil {
		t.Fatalf("NewCompressedReader none: %v", err)
	}
	defer reader.Close()
	buf := make([]byte, 64)
	if _, err := reader.Read(buf); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("read melebihi batas none = %v, want ErrInvalidArgument", err)
	}
}
