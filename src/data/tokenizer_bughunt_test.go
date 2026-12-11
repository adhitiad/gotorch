package data

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestTokenizerConfigRejectsDuplicateVocabIDs mempin bug-hunt C4:
// ID duplikat membuat peta invers nondeterministik; Validate dan
// pemuatan vocab.json harus menolaknya.
func TestTokenizerConfigRejectsDuplicateVocabIDs(t *testing.T) {
	cfg := &TokenizerConfig{Vocab: map[string]int64{"a": 0, "b": 0}}
	if err := cfg.Validate(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate duplikat: %v, want ErrInvalidArgument", err)
	}
	cfg = &TokenizerConfig{Vocab: map[string]int64{"a": -1}}
	if err := cfg.Validate(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate ID negatif: %v, want ErrInvalidArgument", err)
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "vocab.json")
	if err := os.WriteFile(path, []byte(`{"a":0,"b":0}`), 0o600); err != nil {
		t.Fatal(err)
	}
	loaded := &TokenizerConfig{}
	if err := loaded.loadVocabJSON(path); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("loadVocabJSON duplikat: %v, want ErrInvalidArgument", err)
	}
	// Vocab unik tetap lolos.
	good := &TokenizerConfig{Vocab: map[string]int64{"a": 0, "b": 1}}
	if err := good.Validate(context.Background()); err != nil {
		t.Fatalf("Validate unik: %v", err)
	}
}
