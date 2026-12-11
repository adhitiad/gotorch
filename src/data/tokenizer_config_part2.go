package data

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Validate memeriksa konsistensi konfigurasi: semua ID dalam Merges harus
// merujuk ke token yang ada di Vocab, dan semua special token harus ada di
// Vocab. Mengembalikan error jika konfigurasi tidak konsisten.
func (c *TokenizerConfig) Validate(ctx context.Context) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if c == nil {
		return fmt.Errorf("%w: nil tokenizer config", errs.ErrInvalidState)
	}

	// Validasi ID kosakata unik dan non-negatif (bug-hunt C4): ID
	// duplikat membuat IDToVocab nondeterministik (last-writer-wins
	// menurut urutan iterasi map).
	seenIDs := make(map[int64]string, len(c.Vocab))
	for token, id := range c.Vocab {
		if id < 0 {
			return fmt.Errorf("%w: token %q memiliki ID negatif %d", errs.ErrInvalidArgument, token, id)
		}
		if previous, exists := seenIDs[id]; exists {
			return fmt.Errorf("%w: token %q dan %q berbagi ID %d", errs.ErrInvalidArgument, previous, token, id)
		}
		seenIDs[id] = token
	}

	// Validasi special token.
	for name, token := range c.SpecialTokens {
		if _, ok := c.Vocab[token]; !ok {
			return fmt.Errorf("%w: special token %q (%q) not in vocabulary", errs.ErrInvalidArgument, name, token)
		}
	}

	// Validasi added tokens.
	for _, tok := range c.AddedTokens {
		if _, ok := c.Vocab[tok.Content]; !ok {
			return fmt.Errorf("%w: added token %q not in vocabulary", errs.ErrInvalidArgument, tok.Content)
		}
	}

	// Validasi merges: ID hasil penggabungan harus ada di vocab.
	for _, rule := range c.Merges {
		if rule.ID >= 0 {
			if _, ok := c.IDToVocab[rule.ID]; !ok {
				return fmt.Errorf("%w: merge rule %q+%q -> ID %d not in vocabulary", errs.ErrInvalidArgument, rule.Left, rule.Right, rule.ID)
			}
		}
	}
	return nil
}
