package data

import (
	"bytes"
	"compress/gzip"
	"io"
	"testing"
)

func FuzzDataDecodeImage(f *testing.F) {
	f.Add([]byte("not an image"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		_, _ = DecodeImage(bytes.NewReader(data), ImageDecodeOptions{})
	})
}

func FuzzCompressedReaderStream(f *testing.F) {
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	if _, err := gw.Write([]byte("hello fuzz")); err != nil {
		f.Fatalf("gzip write: %v", err)
	}
	if err := gw.Close(); err != nil {
		f.Fatalf("gzip close: %v", err)
	}
	f.Add(buf.Bytes())
	f.Add([]byte("plain uncompressed bytes"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		format := CompressionNone
		if len(data) > 0 && data[0]%2 == 0 {
			format = CompressionGzip
		}
		rc, err := NewCompressedReader(bytes.NewReader(data), CompressedReaderOptions{
			Format:               format,
			MaxDecompressedBytes: 4096,
		})
		if err != nil {
			return
		}
		defer rc.Close()
		_, _ = io.Copy(io.Discard, io.LimitReader(rc, 8192))
	})
}
