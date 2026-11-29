package data

import (
	"context"
	"testing"
)

func TestWordPieceUnicode(t *testing.T) {
	tokenizer := NewWordPieceTokenizer(false, DefaultSpecialIDs())
	texts := []string{
		"café",
		"naïve",
		"résumé",
		"日本語",
		"Ελληνικά",
		"🎉emoji🎉",
	}
	if err := tokenizer.Train(texts, 300); err != nil {
		t.Fatalf("Train: %v", err)
	}

	for _, text := range texts {
		encoding, err := tokenizer.Encode(context.Background(), text)
		if err != nil {
			t.Fatalf("Encode %q: %v", text, err)
		}
		decoded, err := tokenizer.Decode(context.Background(), encoding.IDs())
		if err != nil {
			t.Fatalf("Decode %q: %v", text, err)
		}
		if decoded != text {
			t.Fatalf("decode round-trip %q = %q, diharapkan %q", text, decoded, text)
		}
	}
}

func TestWordPieceByteLevel(t *testing.T) {
	tokenizer := NewWordPieceTokenizer(true, DefaultSpecialIDs())
	texts := []string{
		"hello world",
		"café",
		"日本語",
	}
	if err := tokenizer.Train(texts, 300); err != nil {
		t.Fatalf("Train byte-level: %v", err)
	}

	for _, text := range texts {
		encoding, err := tokenizer.Encode(context.Background(), text)
		if err != nil {
			t.Fatalf("Encode byte-level %q: %v", text, err)
		}
		decoded, err := tokenizer.Decode(context.Background(), encoding.IDs())
		if err != nil {
			t.Fatalf("Decode byte-level %q: %v", text, err)
		}
		if decoded != text {
			t.Fatalf("byte-level decode round-trip %q = %q, diharapkan %q", text, decoded, text)
		}
	}
}

func TestWordPieceMixedScripts(t *testing.T) {
	tokenizer := NewWordPieceTokenizer(false, DefaultSpecialIDs())
	if err := tokenizer.Train([]string{"hello 世界", "hello 世界", "goodbye 世界"}, 200); err != nil {
		t.Fatalf("Train mixed scripts: %v", err)
	}

	encoding, err := tokenizer.Encode(context.Background(), "hello 世界")
	if err != nil {
		t.Fatalf("Encode mixed scripts: %v", err)
	}
	decoded, err := tokenizer.Decode(context.Background(), encoding.IDs())
	if err != nil {
		t.Fatalf("Decode mixed scripts: %v", err)
	}
	if decoded != "hello 世界" {
		t.Fatalf("mixed scripts decode = %q, diharapkan hello 世界", decoded)
	}
}
