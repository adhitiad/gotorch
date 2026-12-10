package data

import (
	"bytes"
	"context"
	"encoding/binary"
	"hash/crc32"
	"io"
	"strings"
	"testing"
)

// PNG yang hanya berisi header IHDR berdimensi besar (tanpa IDAT)
// harus ditolak oleh batas piksel dari header sebelum decode penuh
// mencoba mengalokasikan pixmap.
func TestBughuntDecodeImageRejectsHugeHeaderBeforeDecode(t *testing.T) {
	var buf bytes.Buffer
	buf.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	chunkType := []byte("IHDR")
	ihdr := make([]byte, 13)
	binary.BigEndian.PutUint32(ihdr[0:4], 2000)
	binary.BigEndian.PutUint32(ihdr[4:8], 2000)
	ihdr[8] = 8 // bit depth
	ihdr[9] = 2 // color type RGB
	var lenBytes [4]byte
	binary.BigEndian.PutUint32(lenBytes[:], uint32(len(ihdr)))
	buf.Write(lenBytes[:])
	buf.Write(chunkType)
	buf.Write(ihdr)
	crc := crc32.NewIEEE()
	_, _ = crc.Write(chunkType)
	_, _ = crc.Write(ihdr)
	var crcBytes [4]byte
	binary.BigEndian.PutUint32(crcBytes[:], crc.Sum32())
	buf.Write(crcBytes[:])

	_, err := DecodeImage(bytes.NewReader(buf.Bytes()), ImageDecodeOptions{MaxPixels: 10})
	if err == nil || !strings.Contains(err.Error(), "pixel") {
		t.Fatalf("DecodeImage header raksasa terpotong: err=%v, want penolakan batas piksel", err)
	}
}

type countingReader struct {
	r io.Reader
	n int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

// Field CSV raksasa harus berhenti dibaca pada batas rekaman, bukan
// dimaterialisasi seluruhnya (mis. 8MiB) sebelum ditolak.
func TestBughuntCSVFieldLimitStopsReadingEarly(t *testing.T) {
	var sb strings.Builder
	sb.WriteString("a,b\n")
	sb.WriteString(strings.Repeat("x", 8<<20))
	sb.WriteString(",y\n")
	src := &countingReader{r: strings.NewReader(sb.String())}

	source, err := NewCSVSourceFromReader(src)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	if _, err := source.Next(context.Background()); err == nil {
		t.Fatal("field 8MiB diterima")
	}
	if src.n > 5<<20 {
		t.Fatalf("CSV membaca %d byte sebelum menolak field raksasa, want berhenti dekat batas rekaman 4MiB (plus slack buffer)", src.n)
	}
}
