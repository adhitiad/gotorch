package data

import (
	"context"
	"strings"
	"testing"
)

// Regresi bug-hunt pasca-T34: input hanya whitespace harus diperlakukan
// sama dengan input kosong (konsisten dengan SampleText legacy).
func TestT34BugWhitespaceInputMatchesSampleText(t *testing.T) {
	tok := newMockTokenizer()
	collate, err := NewInstructionCollate(tok, 64, TruncateEnd)
	if err != nil {
		t.Fatal(err)
	}
	sample := mustSample(t, map[string]any{"instruction": "hi", "input": "   ", "output": "ho"})
	batch, err := collate.Collate(context.Background(), []Sample{sample}, []int64{0})
	if err != nil {
		t.Fatal(err)
	}
	batchSample, _, err := batch.At(0)
	if err != nil {
		t.Fatal(err)
	}
	ids := t34Value[[]int64](t, batchSample, "input_ids")
	attention := t34Value[[]int64](t, batchSample, "attention_mask")
	realLen := 0
	for _, a := range attention {
		realLen += int(a)
	}
	// Token ID hasil collate harus persis encoding SampleText (mock
	// tokenizer tidak dapat mendecode huruf kapital ke teks aslinya,
	// jadi perbandingan dilakukan pada level ID).
	sampleObj, err := NewInstructionSample("hi", "   ", "ho")
	if err != nil {
		t.Fatal(err)
	}
	wantEnc, err := tok.Encode(context.Background(), sampleObj.SampleText())
	if err != nil {
		t.Fatal(err)
	}
	if len(ids[:realLen]) != len(wantEnc.IDs()) {
		t.Fatalf("ids=%v want SampleText encoding %v", ids[:realLen], wantEnc.IDs())
	}
	for i := range wantEnc.IDs() {
		if ids[i] != wantEnc.IDs()[i] {
			t.Fatalf("ids[%d]=%d want %d (SampleText %q)", i, ids[i], wantEnc.IDs()[i], sampleObj.SampleText())
		}
	}
}

func TestT34BugTemplateWhitespaceInputOmitted(t *testing.T) {
	tokenizer := t34ChatTokenizer(t, false)
	collate, err := NewInstructionCollateWithConfig(tokenizer, t34ChatConfig(t))
	if err != nil {
		t.Fatal(err)
	}
	sample := mustSample(t, map[string]any{"instruction": "hi", "input": "   ", "output": "ho"})
	batch, err := collate.Collate(context.Background(), []Sample{sample}, []int64{0})
	if err != nil {
		t.Fatal(err)
	}
	batchSample, _, err := batch.At(0)
	if err != nil {
		t.Fatal(err)
	}
	ids := t34Value[[]int64](t, batchSample, "input_ids")
	attention := t34Value[[]int64](t, batchSample, "attention_mask")
	realLen := 0
	for _, a := range attention {
		realLen += int(a)
	}
	decoded, err := tokenizer.Decode(context.Background(), ids[:realLen])
	if err != nil {
		t.Fatal(err)
	}
	want := "user\nhi\nassistant\nho"
	if decoded != want {
		t.Fatalf("decoded=%q want %q (input whitespace saja harus dihilangkan)", decoded, want)
	}
	if strings.Contains(decoded, "   ") {
		t.Fatalf("decoded mengandung input whitespace: %q", decoded)
	}
}

// Offset token tidak monoton / terbalik dari tokenizer yang cacat tidak
// boleh menghasilkan batas yang diam-diam salah.
func TestT34BugPromptBoundaryRejectsNonMonotonicOffsets(t *testing.T) {
	full, err := NewEncoding(
		[]int64{98, 97, 99},
		[]string{"b", "a", "c"},
		[][2]int64{{5, 5}, {0, 2}, {2, 4}},
		[]bool{false, false, false},
	)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := NewEncoding(
		[]int64{98},
		[]string{"b"},
		[][2]int64{{0, 2}},
		[]bool{false},
	)
	if err != nil {
		t.Fatal(err)
	}
	if boundary, err := promptBoundaryIDs(full, prompt, 2, 4); err == nil {
		t.Fatalf("offset non-monoton diterima: boundary=%d", boundary)
	}

	reversed, err := NewEncoding(
		[]int64{97},
		[]string{"a"},
		[][2]int64{{2, 0}},
		[]bool{false},
	)
	if err != nil {
		t.Fatal(err)
	}
	prompt2, err := NewEncoding(
		[]int64{97},
		[]string{"a"},
		[][2]int64{{0, 1}},
		[]bool{false},
	)
	if err != nil {
		t.Fatal(err)
	}
	if boundary, err := promptBoundaryIDs(reversed, prompt2, 1, 1); err == nil {
		t.Fatalf("offset terbalik diterima: boundary=%d", boundary)
	}
}
