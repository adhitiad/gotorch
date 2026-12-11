package data

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestJSONLRejectsDuplicateKeys mempin bug-hunt C5: kunci duplikat
// (termasuk di nested object) ditolak, bukan last-wins diam-diam.
func TestJSONLRejectsDuplicateKeys(t *testing.T) {
	for name, line := range map[string]string{
		"tingkat atas": `{"instruction":"a","instruction":"b","output":"x"}` + "\n",
		"nested":       `{"output":{"v":1,"v":2}}` + "\n",
	} {
		source := NewJSONLSourceFromReader(strings.NewReader(line))
		_, err := source.Next(context.Background())
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: %v, want ErrInvalidArgument", name, err)
		}
		if !strings.Contains(err.Error(), "duplicate") {
			t.Fatalf("%s: error harus menyebut duplikat, dapat %q", name, err)
		}
		_ = source.Close()
	}
	// Tanpa duplikat tetap diterima.
	source := NewJSONLSourceFromReader(strings.NewReader("{\"instruction\":\"a\",\"output\":\"x\"}\n"))
	defer source.Close()
	sample, err := source.Next(context.Background())
	if err != nil {
		t.Fatalf("JSONL normal: %v", err)
	}
	if v, _ := sample.Value("instruction"); v != "a" {
		t.Fatalf("instruction=%v, want a", v)
	}
}

// TestCSVRejectsDuplicateHeaders mempin bug-hunt C6: nama kolom
// duplikat (setelah TrimSpace) ditolak saat konstruksi.
func TestCSVRejectsDuplicateHeaders(t *testing.T) {
	for name, content := range map[string]string{
		"duplikat persis":       "id,id\n1,2\n",
		"duplikat setelah trim": "id, id \n1,2\n",
	} {
		if _, err := NewCSVSourceFromReader(strings.NewReader(content)); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: %v, want ErrInvalidArgument", name, err)
		}
	}
	source, err := NewCSVSourceFromReader(strings.NewReader("id,name\n1,foo\n"))
	if err != nil {
		t.Fatalf("CSV normal: %v", err)
	}
	defer source.Close()
}
