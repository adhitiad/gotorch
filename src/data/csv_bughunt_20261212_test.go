package data

import (
	"bytes"
	"encoding/csv"
	"errors"
	"io"
	"strings"
	"testing"
)

// Regresi C1: escape "" yang terbelah tepat di batas chunk bufio
// 4096 membuat pelacak quote csvLimitedReader kehilangan sinkronisasi
// (quote terakhir chunk dianggap penutup). Newline tertanam sesudahnya
// me-reset hitungan record sehingga record raksasa lolos limiter dan
// teralokasi penuh di csv.Reader sebelum pemeriksaan pasca-baca.
func TestCSVConfirmedLimiterSplitEscape(t *testing.T) {
	var buf bytes.Buffer
	buf.WriteString("a\n") // offset 0..1
	buf.WriteByte('"')     // offset 2: quote pembuka
	buf.WriteString(strings.Repeat("x", 4092))
	// offset 3..4094 filler; offset 4095 = quote pertama pasangan
	// escape yang terbelah antar-chunk 4096.
	buf.WriteString("\"\"")
	// Konten quote dengan newline tertanam berulang hingga record
	// asli melampaui batas 4 MiB bila limiter bekerja.
	chunk := strings.Repeat("y", 1000) + "\n"
	for buf.Len() < 5*1024*1024 {
		buf.WriteString(chunk)
	}
	buf.WriteString("\"\n")
	data := buf.Bytes()
	if data[4095] != '"' || data[4096] != '"' {
		t.Fatalf("fixture layout wrong at 4095/4096: %q %q", data[4095], data[4096])
	}

	limiter := &csvLimitedReader{r: bytes.NewReader(data), fieldStart: true}
	reader := csv.NewReader(limiter)
	reader.LazyQuotes = true
	header, err := reader.Read()
	if err != nil || len(header) != 1 || header[0] != "a" {
		t.Fatalf("header = %v/%v", header, err)
	}
	record, err := reader.Read()
	if err == nil {
		total := 0
		for _, f := range record {
			total += len(f)
		}
		if total > maxCSVRecordBytes {
			t.Fatalf("record of %d bytes bypassed the %d-byte limiter (split escape desync)", total, maxCSVRecordBytes)
		}
		t.Fatalf("oversized record read without limiter error (record fields=%d)", len(record))
	}
	if !errors.Is(err, errCSVRecordTooLarge) && !strings.Contains(err.Error(), "csv record limit") {
		// csv.Reader dapat membungkus error pembaca; yang penting
		// limiter menghentikan dengan errornya, bukan record raksasa.
		if !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("record read err = %v, want limiter error", err)
		}
	}
}
