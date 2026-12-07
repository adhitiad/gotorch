package data

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestTokenizeTextStableOutput(t *testing.T) {
	tokenizer := NewByteTokenizer()
	result, err := TokenizeText(context.Background(), tokenizer, "hi")
	if err != nil {
		t.Fatalf("TokenizeText: %v", err)
	}
	// BOS + 'h' + 'i' + EOS.
	if result.Len() != 4 || result.SequenceLength() != 4 {
		t.Fatalf("Len/SequenceLength = %d/%d, want 4", result.Len(), result.SequenceLength())
	}
	if len(result.Tokens) != 4 || len(result.TokenOffsets) != 4 || len(result.SpecialMask) != 4 {
		t.Fatalf("slice tidak sejajar: %+v", result)
	}
	for i, valid := range result.AttentionMask {
		if !valid {
			t.Fatalf("AttentionMask[%d] = false, tokenisasi tanpa padding harus semua true", i)
		}
	}
	if !result.SpecialMask[0] || !result.SpecialMask[3] {
		t.Fatalf("SpecialMask tepi harus true (BOS/EOS): %v", result.SpecialMask)
	}
	if err := result.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	sample, err := result.ToSample()
	if err != nil {
		t.Fatalf("ToSample: %v", err)
	}
	if value, _ := sample.Value("sequence_length"); value != int64(4) {
		t.Fatalf("sequence_length = %v, want 4", value)
	}
	if ids, _ := sample.Value("token_ids"); len(ids.([]int64)) != 4 {
		t.Fatalf("token_ids = %v", ids)
	}

	bad := TokenizedText{TokenIDs: []int64{1}, AttentionMask: []bool{true, false}}
	if err := bad.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate tidak sejajar = %v, want ErrInvalidArgument", err)
	}
	if _, err := TokenizeText(context.Background(), nil, "x"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("TokenizeText tokenizer nil = %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := TokenizeText(ctx, tokenizer, "x"); !errors.Is(err, context.Canceled) {
		t.Fatalf("TokenizeText ctx batal = %v, want context.Canceled", err)
	}
}

func TestValidateTokenizerAgainstRequirements(t *testing.T) {
	tokenizer := NewByteTokenizer()
	requirements := TokenizerRequirements{
		VocabSize:        tokenizer.VocabSize(),
		RequiredSpecials: []string{"[BOS]", "[EOS]", "[PAD]"},
	}
	if err := ValidateTokenizer(tokenizer, requirements); err != nil {
		t.Fatalf("ValidateTokenizer yang cocok: %v", err)
	}
	wrongVocab := requirements
	wrongVocab.VocabSize = tokenizer.VocabSize() + 1
	if err := ValidateTokenizer(tokenizer, wrongVocab); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("vocab salah = %v, want ErrInvalidArgument", err)
	}
	missing := requirements
	missing.RequiredSpecials = []string{"[NOTREAL]"}
	if err := ValidateTokenizer(tokenizer, missing); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("special hilang = %v, want ErrInvalidArgument", err)
	}
	if err := ValidateTokenizer(nil, requirements); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("tokenizer nil = %v, want ErrInvalidArgument", err)
	}
}
