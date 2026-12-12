package data

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// VocabSize implements Tokenizer.
func (t *WordPieceTokenizer) VocabSize() int64 {
	if t == nil {
		return 0
	}
	return int64(len(t.vocab))
}

// SpecialTokens implements Tokenizer.
func (t *WordPieceTokenizer) SpecialTokens() map[string]int64 {
	if t == nil {
		return nil
	}
	return appendMap(nil, t.special)
}

// ID implements Tokenizer.
func (t *WordPieceTokenizer) ID(token string) int64 {
	if t == nil {
		return -1
	}
	if id, ok := t.vocab[token]; ok {
		return id
	}
	return -1
}

// Token implements Tokenizer.
func (t *WordPieceTokenizer) Token(id int64) string {
	if t == nil {
		return ""
	}
	if tok, ok := t.idToToken[id]; ok {
		return tok
	}
	return ""
}

// NewWordPieceTokenizerWithVocab membentuk WordPieceTokenizer dengan kosakata
// yang ditentukan secara langsung (untuk pengujian kompatibilitas).
func NewWordPieceTokenizerWithVocab(vocab map[string]int64, special map[string]int64) (*WordPieceTokenizer, error) {
	if len(vocab) == 0 {
		return nil, fmt.Errorf("%w: empty vocabulary", errs.ErrInvalidArgument)
	}
	spec := appendMap(nil, special)
	idToToken := make(map[int64]string, len(vocab))
	for token, id := range vocab {
		idToToken[id] = token
	}
	return &WordPieceTokenizer{
		vocab:       appendMap(nil, vocab),
		idToToken:   idToToken,
		special:     spec,
		trained:     true,
		maxPieceLen: vocabMaxPieceLen(vocab),
	}, nil
}
