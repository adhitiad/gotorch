package data

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// Algoritme tokenizer yang dapat dipilih eksplisit pada factory.
const (
	TokenizerAlgorithmBPE       = "bpe"
	TokenizerAlgorithmByteBPE   = "byte-bpe"
	TokenizerAlgorithmWordPiece = "wordpiece"
	TokenizerAlgorithmUnigram   = "unigram"
	TokenizerAlgorithmByte      = "byte"
)

// validateConfigVocab memeriksa kosakata config untuk factory: tidak
// kosong, ID unik, dan kontigu 0..n-1 (agar Token(id) lengkap dan digest
// kosakata dapat dihitung).
func validateConfigVocab(cfg *TokenizerConfig) (map[string]int64, map[int64]string, error) {
	if cfg == nil || len(cfg.Vocab) == 0 {
		return nil, nil, fmt.Errorf("%w: tokenizer config has no vocabulary", errs.ErrInvalidArgument)
	}
	vocab := make(map[string]int64, len(cfg.Vocab))
	inverse := make(map[int64]string, len(cfg.Vocab))
	for token, id := range cfg.Vocab {
		if token == "" {
			return nil, nil, fmt.Errorf("%w: vocabulary contains empty token", errs.ErrInvalidArgument)
		}
		if id < 0 {
			return nil, nil, fmt.Errorf("%w: token %q has negative id %d", errs.ErrInvalidArgument, token, id)
		}
		if existing, dup := inverse[id]; dup {
			return nil, nil, fmt.Errorf("%w: duplicate vocabulary id %d for %q and %q", errs.ErrInvalidArgument, id, existing, token)
		}
		vocab[token] = id
		inverse[id] = token
	}
	for id := int64(0); id < int64(len(vocab)); id++ {
		if _, ok := inverse[id]; !ok {
			return nil, nil, fmt.Errorf("%w: vocabulary ids must be contiguous from 0 (missing %d)", errs.ErrInvalidArgument, id)
		}
	}
	return vocab, inverse, nil
}

// resolveConfigSpecials memetakan special token config ke token->ID.
// Nama pada SpecialTokens dipetakan ke string tokennya lalu ke ID
// kosakata; token tambahan memakai ID eksplisitnya bila tidak ada di
// kosakata. Konflik ID dan token special yang hilang dari kosakata
// ditolak eksplisit.
func resolveConfigSpecials(cfg *TokenizerConfig, vocab map[string]int64, inverse map[int64]string) (map[string]int64, error) {
	special := make(map[string]int64)
	byID := make(map[int64]string)
	add := func(token string, id int64) error {
		if existing, dup := special[token]; dup && existing != id {
			return fmt.Errorf("%w: special token %q has conflicting ids %d and %d", errs.ErrInvalidArgument, token, existing, id)
		}
		if other, dup := byID[id]; dup && other != token {
			return fmt.Errorf("%w: special tokens %q and %q share id %d", errs.ErrInvalidArgument, other, token, id)
		}
		if inverseToken, ok := inverse[id]; ok && inverseToken != token {
			return fmt.Errorf("%w: special token %q id %d collides with vocabulary token %q", errs.ErrInvalidArgument, token, id, inverseToken)
		}
		special[token] = id
		byID[id] = token
		return nil
	}
	for name, token := range cfg.SpecialTokens {
		id, ok := vocab[token]
		if !ok {
			return nil, fmt.Errorf("%w: special token %q (%s) not in vocabulary", errs.ErrInvalidArgument, name, token)
		}
		if err := add(token, id); err != nil {
			return nil, err
		}
	}
	for _, added := range cfg.AddedTokens {
		if id, ok := vocab[added.Content]; ok {
			if added.ID >= 0 && added.ID != id {
				return nil, fmt.Errorf("%w: added token %q id %d differs from vocabulary id %d", errs.ErrInvalidArgument, added.Content, added.ID, id)
			}
			if err := add(added.Content, id); err != nil {
				return nil, err
			}
			continue
		}
		if added.ID < 0 {
			return nil, fmt.Errorf("%w: added token %q not in vocabulary and has no valid id", errs.ErrInvalidArgument, added.Content)
		}
		if err := add(added.Content, added.ID); err != nil {
			return nil, err
		}
	}
	return special, nil
}

func buildBPEFromConfig(cfg *TokenizerConfig, byteLevel bool) (Tokenizer, error) {
	vocab, inverse, err := validateConfigVocab(cfg)
	if err != nil {
		return nil, err
	}
	special, err := resolveConfigSpecials(cfg, vocab, inverse)
	if err != nil {
		return nil, err
	}
	rules := append([]MergeRule(nil), cfg.Merges...)
	sort.Slice(rules, func(i, j int) bool { return rules[i].Rank < rules[j].Rank })
	merges := make([]mergeRule, 0, len(rules))
	mergeIdx := make(map[[2]int64]int, len(rules))
	revSpec := make(map[int64]string, len(special))
	for token, id := range special {
		revSpec[id] = token
	}
	for _, rule := range rules {
		leftID, ok := vocab[rule.Left]
		if !ok {
			return nil, fmt.Errorf("%w: merge left token %q not in vocabulary", errs.ErrInvalidArgument, rule.Left)
		}
		rightID, ok := vocab[rule.Right]
		if !ok {
			return nil, fmt.Errorf("%w: merge right token %q not in vocabulary", errs.ErrInvalidArgument, rule.Right)
		}
		mergedID, ok := vocab[rule.Left+rule.Right]
		if !ok {
			return nil, fmt.Errorf("%w: merged token %q not in vocabulary", errs.ErrInvalidArgument, rule.Left+rule.Right)
		}
		mergeIdx[[2]int64{leftID, rightID}] = len(merges)
		merges = append(merges, mergeRule{left: leftID, right: rightID, id: mergedID, rank: rule.Rank})
	}
	return &BPETokenizer{
		vocab:     vocab,
		idToToken: inverse,
		merges:    merges,
		mergeIdx:  mergeIdx,
		special:   special,
		revSpec:   revSpec,
		byteLevel: byteLevel,
		trained:   true,
	}, nil
}

// NewTokenizerFromConfig membentuk tokenizer dari aset config dengan
// algoritme yang dipilih eksplisit. Algoritme yang didukung:
// "bpe" (rune/Char BPE atas kosakata+merges config), "byte-bpe" (unit
// byte), "wordpiece", "unigram" (log-prob seragam deterministik sebagai
// prior bila config tidak membawa probabilitas), dan "byte" (byte tetap
// 263 token, kosakata config diabaikan). Algoritme lain ditolak; tidak
// ada fallback diam-diam antaralgoritme. Kosakata harus kontigu dari 0.
func NewTokenizerFromConfig(cfg *TokenizerConfig, algorithm string) (Tokenizer, error) {
	if cfg == nil {
		return nil, fmt.Errorf("%w: nil tokenizer config", errs.ErrInvalidArgument)
	}
	switch algorithm {
	case TokenizerAlgorithmByte:
		if len(cfg.SpecialTokens) > 0 || len(cfg.AddedTokens) > 0 {
			return nil, fmt.Errorf("%w: byte tokenizer uses fixed special ids; config specials are not supported", errs.ErrInvalidArgument)
		}
		return NewByteTokenizer(), nil
	case TokenizerAlgorithmBPE:
		return buildBPEFromConfig(cfg, false)
	case TokenizerAlgorithmByteBPE:
		return buildBPEFromConfig(cfg, true)
	case TokenizerAlgorithmWordPiece:
		vocab, inverse, err := validateConfigVocab(cfg)
		if err != nil {
			return nil, err
		}
		special, err := resolveConfigSpecials(cfg, vocab, inverse)
		if err != nil {
			return nil, err
		}
		return NewWordPieceTokenizerWithVocab(vocab, special)
	case TokenizerAlgorithmUnigram:
		vocab, inverse, err := validateConfigVocab(cfg)
		if err != nil {
			return nil, err
		}
		special, err := resolveConfigSpecials(cfg, vocab, inverse)
		if err != nil {
			return nil, err
		}
		uniform := -math.Log(float64(len(vocab)))
		logProb := make(map[int64]float64, len(vocab))
		for _, id := range vocab {
			logProb[id] = uniform
		}
		return NewUnigramTokenizerWithVocab(vocab, logProb, special)
	default:
		return nil, fmt.Errorf("%w: unsupported tokenizer algorithm %q (want bpe, byte-bpe, wordpiece, unigram, or byte)", errs.ErrInvalidArgument, algorithm)
	}
}
