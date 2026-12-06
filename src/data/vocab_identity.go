package data

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ComputeVocabularyDigest menghitung identitas kosakata yang deterministik
// untuk sebuah Tokenizer: SHA-256 atas daftar token terurut ID
// (dengan panjang eksplisit per token) ditambah special token terurut nama.
// Dua tokenizer dengan kosakata dan special token sama menghasilkan digest
// yang sama; perbedaan satu token mengubah digest. Tokenizer yang tidak
// mengekspos kosakata lengkapnya lewat Token(id) (misalnya TokenizerFunc
// untuk token reguler) menghasilkan error eksplisit, bukan digest keliru.
func ComputeVocabularyDigest(tok Tokenizer) (string, error) {
	if tok == nil {
		return "", fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidArgument)
	}
	vocabSize := tok.VocabSize()
	if vocabSize < 0 {
		return "", fmt.Errorf("%w: negative vocabulary size %d", errs.ErrInvalidState, vocabSize)
	}
	h := sha256.New()
	for id := int64(0); id < vocabSize; id++ {
		token := tok.Token(id)
		if token == "" {
			return "", fmt.Errorf("%w: tokenizer does not expose token for ID %d; vocabulary digest unavailable", errs.ErrInvalidState, id)
		}
		fmt.Fprintf(h, "%d:%d:%s;", id, len(token), token)
	}
	specials := tok.SpecialTokens()
	names := make([]string, 0, len(specials))
	for name := range specials {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		fmt.Fprintf(h, "special:%s=%d;", name, specials[name])
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

// NormalizeText menerapkan operasi normalisasi teks yang dikenal secara
// berurutan. Operasi tak dikenal ditolak agar kesalahan konfigurasi tidak
// diam-diam menjadi no-op.
func NormalizeText(text string, ops []TextNormalization) (string, error) {
	result := text
	for _, op := range ops {
		switch op {
		case LowerCase:
			result = strings.ToLower(result)
		case TrimSpaces:
			result = strings.TrimSpace(result)
		case CollapseWhitespace:
			result = strings.Join(strings.Fields(result), " ")
		default:
			return "", fmt.Errorf("%w: unknown text normalization %q", errs.ErrInvalidArgument, op)
		}
	}
	return result, nil
}
