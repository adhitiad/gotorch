package data

import (
	"context"
	"testing"
)

func TestBPETokenizerEncodingStructure(t *testing.T) {
	tokenizer := NewCharLevelBPETokenizer(100, DefaultSpecialIDs())
	if err := tokenizer.Train([]string{"ab"}, 100); err != nil {
		t.Fatalf("Train: %v", err)
	}

	encoding, err := tokenizer.Encode(context.Background(), "ab")
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if len(encoding.IDs()) != len(encoding.Tokens()) {
		t.Fatal("panjang IDs dan Tokens harus sama")
	}
	if len(encoding.IDs()) != len(encoding.Offsets()) {
		t.Fatal("panjang IDs dan Offsets harus sama")
	}
	if len(encoding.IDs()) != len(encoding.SpecialTokensMask()) {
		t.Fatal("panjang IDs dan SpecialTokensMask harus sama")
	}
	if encoding.Len() != len(encoding.IDs()) {
		t.Fatalf("Len = %d, tidak sama dengan len(IDs) = %d", encoding.Len(), len(encoding.IDs()))
	}

	cloned := encoding.Clone()
	cloned.IDs()[0] = 99
	if encoding.IDs()[0] == 99 {
		t.Fatal("Clone tidak independen untuk IDs")
	}
}
