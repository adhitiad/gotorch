package data

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// TokenizedText adalah hasil tokenisasi stabil satu teks: semua slice
// sejajar per token dan AttentionMask menandai token asli (tokenisasi
// sendiri tidak pernah melakukan padding; padding adalah pekerjaan
// collate). SequenceLength selalu sama dengan Len(TokenIDs).
type TokenizedText struct {
	Text          string
	TokenIDs      []int64
	Tokens        []string
	TokenOffsets  [][2]int64
	AttentionMask []bool
	SpecialMask   []bool
}

// Len mengembalikan jumlah token.
func (t TokenizedText) Len() int { return len(t.TokenIDs) }

// SequenceLength mengembalikan jumlah token (panjang sekuens hasil tokenisasi).
func (t TokenizedText) SequenceLength() int { return len(t.TokenIDs) }

// Validate memeriksa semua slice sejajar panjangnya.
func (t TokenizedText) Validate() error {
	n := len(t.TokenIDs)
	if len(t.Tokens) != n || len(t.TokenOffsets) != n || len(t.AttentionMask) != n || len(t.SpecialMask) != n {
		return fmt.Errorf("%w: tokenized text slice lengths differ: ids=%d tokens=%d offsets=%d attention=%d special=%d",
			errs.ErrInvalidArgument, n, len(t.Tokens), len(t.TokenOffsets), len(t.AttentionMask), len(t.SpecialMask))
	}
	return nil
}

// TokenizeText menjalankan tokenizer dan menyalin hasilnya ke TokenizedText
// yang stabil. AttentionMask seluruhnya true (tidak ada padding di sini).
func TokenizeText(ctx context.Context, tokenizer Tokenizer, text string) (TokenizedText, error) {
	if err := checkContext(ctx); err != nil {
		return TokenizedText{}, err
	}
	if isNil(tokenizer) {
		return TokenizedText{}, fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidArgument)
	}
	encoding, err := tokenizer.Encode(ctx, text)
	if err != nil {
		return TokenizedText{}, err
	}
	if encoding == nil {
		return TokenizedText{}, fmt.Errorf("%w: tokenizer returned nil encoding", errs.ErrInvalidState)
	}
	ids := encoding.IDs()
	attention := make([]bool, len(ids))
	for i := range attention {
		attention[i] = true
	}
	result := TokenizedText{
		Text:          text,
		TokenIDs:      ids,
		Tokens:        encoding.Tokens(),
		TokenOffsets:  encoding.Offsets(),
		AttentionMask: attention,
		SpecialMask:   encoding.SpecialTokensMask(),
	}
	if err := result.Validate(); err != nil {
		return TokenizedText{}, err
	}
	return result, nil
}

// ToSample mengubah hasil tokenisasi menjadi Sample dengan field
// text/token_ids/attention_mask/special_mask/token_offsets/sequence_length
// yang siap dipakai collate tensor/tokenizer downstream.
func (t TokenizedText) ToSample() (Sample, error) {
	if err := t.Validate(); err != nil {
		return Sample{}, err
	}
	return NewSample(map[string]any{
		"text":            t.Text,
		"token_ids":       append([]int64(nil), t.TokenIDs...),
		"attention_mask":  append([]bool(nil), t.AttentionMask...),
		"special_mask":    append([]bool(nil), t.SpecialMask...),
		"token_offsets":   append([][2]int64(nil), t.TokenOffsets...),
		"sequence_length": int64(len(t.TokenIDs)),
	})
}

// TokenizerRequirements mendeskripsikan kebutuhan tokenizer untuk sebuah
// model, merujuk manifest kompatibilitas TASK_6: vocab size harus sama
// dengan VocabularySize pada ModelConfig, dan setiap nama token khusus
// yang dibutuhkan model harus terdaftar pada tokenizer.
type TokenizerRequirements struct {
	VocabSize        int64
	RequiredSpecials []string
}

// Validate memeriksa bentuk kebutuhan (vocab non-negatif, nama khusus tidak kosong).
func (r TokenizerRequirements) Validate() error {
	if r.VocabSize < 0 {
		return fmt.Errorf("%w: negative tokenizer vocab size %d", errs.ErrInvalidArgument, r.VocabSize)
	}
	for _, name := range r.RequiredSpecials {
		if name == "" {
			return fmt.Errorf("%w: empty required special token name", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// ValidateTokenizer memeriksa tokenizer terhadap kebutuhan model: ukuran
// vocab harus sama bila VocabSize > 0, setiap token khusus wajib harus
// terdaftar, dan setiap ID khusus harus berada dalam [0, VocabSize).
func ValidateTokenizer(tokenizer Tokenizer, requirements TokenizerRequirements) error {
	if isNil(tokenizer) {
		return fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidArgument)
	}
	if err := requirements.Validate(); err != nil {
		return err
	}
	vocabSize := tokenizer.VocabSize()
	if vocabSize < 0 {
		return fmt.Errorf("%w: tokenizer reports negative vocab size %d", errs.ErrInvalidState, vocabSize)
	}
	if requirements.VocabSize > 0 && vocabSize != requirements.VocabSize {
		return fmt.Errorf("%w: tokenizer vocab size %d does not match required %d", errs.ErrInvalidArgument, vocabSize, requirements.VocabSize)
	}
	specials := tokenizer.SpecialTokens()
	for _, name := range requirements.RequiredSpecials {
		id, ok := specials[name]
		if !ok {
			return fmt.Errorf("%w: tokenizer missing required special token %q", errs.ErrInvalidArgument, name)
		}
		if vocabSize > 0 && (id < 0 || id >= vocabSize) {
			return fmt.Errorf("%w: special token %q id %d outside vocab [0,%d)", errs.ErrInvalidArgument, name, id, vocabSize)
		}
	}
	return nil
}
