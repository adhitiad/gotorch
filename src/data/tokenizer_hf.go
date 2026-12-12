package data

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas berkas tokenizer.json: parser ini adalah subset ByteLevel BPE
// yang terverifikasi terhadap tokenizer.json terpin SmolLM2. Normalizer
// dan post-processor selain null, model selain BPE, byte-fallback, dan
// added-token dengan single_word/lstrip/rstrip ditolak eksplisit
// alih-alih diterapkan secara keliru.
const maxHuggingFaceTokenizerJSONBytes int64 = 64 << 20

const maxHuggingFaceTokenizerVocabSize = 1 << 20

type hfAddedToken struct {
	ID         int64  `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	Lstrip     bool   `json:"lstrip"`
	Rstrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type hfModelJSON struct {
	Type                    string            `json:"type"`
	Dropout                 json.RawMessage   `json:"dropout"`
	UnkToken                *string           `json:"unk_token"`
	ContinuingSubwordPrefix *string           `json:"continuing_subword_prefix"`
	EndOfWordSuffix         *string           `json:"end_of_word_suffix"`
	FuseUNK                 bool              `json:"fuse_unk"`
	ByteFallback            bool              `json:"byte_fallback"`
	IgnoreMerges            bool              `json:"ignore_merges"`
	Vocab                   map[string]int64  `json:"vocab"`
	Merges                  []json.RawMessage `json:"merges"`
}

type hfTokenizerFileJSON struct {
	Version       string          `json:"version"`
	Truncation    json.RawMessage `json:"truncation"`
	Padding       json.RawMessage `json:"padding"`
	Legacy        json.RawMessage `json:"legacy"`
	AddedTokens   []hfAddedToken  `json:"added_tokens"`
	Normalizer    json.RawMessage `json:"normalizer"`
	PreTokenizer  json.RawMessage `json:"pre_tokenizer"`
	PostProcessor json.RawMessage `json:"post_processor"`
	Decoder       json.RawMessage `json:"decoder"`
	Model         hfModelJSON     `json:"model"`
}

type hfPreTokenizerJSON struct {
	Type             string            `json:"type"`
	Pretokenizers    []json.RawMessage `json:"pretokenizers"`
	AddPrefixSpace   *bool             `json:"add_prefix_space"`
	TrimOffsets      *bool             `json:"trim_offsets"`
	UseRegex         *bool             `json:"use_regex"`
	Alphabet         []string          `json:"alphabet"`
	IndividualDigits *bool             `json:"individual_digits"`
}

type hfStageKind uint8

const (
	hfStageDigits hfStageKind = iota + 1
	hfStageByteLevel
)

// maxAddedTokens membatasi jumlah added token tokenizer.json agar
// pembuatan bucket dan pemindaian teks tetap terikat.
const maxAddedTokens = 4096

type hfPreStage struct {
	kind             hfStageKind
	individualDigits bool
	useRegex         bool
}

// HuggingFaceByteLevelTokenizer adalah tokenizer BPE ByteLevel hasil
// pemuaian subset tokenizer.json yang didukung parser ini: normalizer
// null, pre-tokenizer Sequence opsional [Digits, ByteLevel] atau
// ByteLevel tunggal, post-processor null, model BPE tanpa byte
// fallback, dan decoder ByteLevel. Encode mengikuti pipeline HF
// (added-token extraction, digits, ByteLevel regex + byte mapping,
// merge berdasarkan rank). Decode melewati special token seperti
// tokenizer Go lain di paket ini. Instance immutable dan aman untuk
// panggilan bersamaan.
type HuggingFaceByteLevelTokenizer struct {
	vocab        map[string]int64
	idToToken    map[int64]string
	merges       map[[2]string]int
	addedTokens  []hfAddedToken
	special      map[string]int64
	specialByID  map[int64]string
	stages       []hfPreStage
	decoderByte  bool
	hasUNK       bool
	unkID        int64
	byteAlphabet [256]rune
	byteReverse  map[rune]byte
}

var _ Tokenizer = (*HuggingFaceByteLevelTokenizer)(nil)

// LoadHuggingFaceByteLevelTokenizerFile membaca tokenizer.json dari
// berkas dengan batas ukuran eksplisit lalu memuainya.
func LoadHuggingFaceByteLevelTokenizerFile(path string) (*HuggingFaceByteLevelTokenizer, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() > maxHuggingFaceTokenizerJSONBytes {
		return nil, fmt.Errorf("%w: tokenizer.json exceeds %d bytes", errs.ErrInvalidArgument, maxHuggingFaceTokenizerJSONBytes)
	}
	data, err := io.ReadAll(io.LimitReader(file, maxHuggingFaceTokenizerJSONBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxHuggingFaceTokenizerJSONBytes {
		return nil, fmt.Errorf("%w: tokenizer.json exceeds %d bytes", errs.ErrInvalidArgument, maxHuggingFaceTokenizerJSONBytes)
	}
	return LoadHuggingFaceByteLevelTokenizerJSON(data)
}

// LoadHuggingFaceByteLevelTokenizerJSON memuai tokenizer.json subset
// ByteLevel BPE yang didukung. Field yang tidak dikenal ditolak agar
// perubahan format produser tidak pernah dibaca secara keliru.
func LoadHuggingFaceByteLevelTokenizerJSON(data []byte) (*HuggingFaceByteLevelTokenizer, error) {
	if int64(len(data)) > maxHuggingFaceTokenizerJSONBytes {
		return nil, fmt.Errorf("%w: tokenizer.json exceeds %d bytes", errs.ErrInvalidArgument, maxHuggingFaceTokenizerJSONBytes)
	}
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("%w: tokenizer.json is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	var parsed hfTokenizerFileJSON
	if err := decodeHFTokenizerJSON(data, &parsed); err != nil {
		return nil, err
	}
	for _, component := range []struct {
		name string
		raw  json.RawMessage
	}{
		{"normalizer", parsed.Normalizer},
		{"post_processor", parsed.PostProcessor},
	} {
		if len(bytes.TrimSpace(component.raw)) != 0 && !bytes.Equal(bytes.TrimSpace(component.raw), []byte("null")) {
			return nil, fmt.Errorf("%w: tokenizer.json %s is not supported by this parser (only null is supported)", errs.ErrUnsupportedTokenizer, component.name)
		}
	}
	stages, err := parseHFPreTokenizerStages(parsed.PreTokenizer)
	if err != nil {
		return nil, err
	}
	decoderByte, err := parseHFDecoder(parsed.Decoder)
	if err != nil {
		return nil, err
	}
	if parsed.Model.Type != "BPE" {
		return nil, fmt.Errorf("%w: tokenizer.json model type %q is not supported, want BPE", errs.ErrUnsupportedTokenizer, parsed.Model.Type)
	}
	if len(bytes.TrimSpace(parsed.Model.Dropout)) != 0 && !bytes.Equal(bytes.TrimSpace(parsed.Model.Dropout), []byte("null")) {
		return nil, fmt.Errorf("%w: tokenizer.json BPE dropout is not supported", errs.ErrUnsupportedTokenizer)
	}
	if parsed.Model.ByteFallback {
		return nil, fmt.Errorf("%w: tokenizer.json BPE byte_fallback is not supported", errs.ErrUnsupportedTokenizer)
	}
	if parsed.Model.IgnoreMerges {
		return nil, fmt.Errorf("%w: tokenizer.json BPE ignore_merges is not supported", errs.ErrUnsupportedTokenizer)
	}
	if parsed.Model.FuseUNK {
		return nil, fmt.Errorf("%w: tokenizer.json BPE fuse_unk is not supported", errs.ErrUnsupportedTokenizer)
	}
	if parsed.Model.ContinuingSubwordPrefix != nil && *parsed.Model.ContinuingSubwordPrefix != "" {
		return nil, fmt.Errorf("%w: tokenizer.json BPE continuing_subword_prefix is not supported", errs.ErrUnsupportedTokenizer)
	}
	if parsed.Model.EndOfWordSuffix != nil && *parsed.Model.EndOfWordSuffix != "" {
		return nil, fmt.Errorf("%w: tokenizer.json BPE end_of_word_suffix is not supported", errs.ErrUnsupportedTokenizer)
	}

	vocab := parsed.Model.Vocab
	if len(vocab) == 0 || len(vocab) > maxHuggingFaceTokenizerVocabSize {
		return nil, fmt.Errorf("%w: tokenizer.json vocab size %d is out of bounds", errs.ErrInvalidArgument, len(vocab))
	}
	idToToken := make(map[int64]string, len(vocab))
	for token, id := range vocab {
		if token == "" || len(token) > 4096 || !utf8.ValidString(token) {
			return nil, fmt.Errorf("%w: tokenizer.json vocab contains an invalid token at id %d", errs.ErrInvalidArgument, id)
		}
		if id < 0 || id > maxHuggingFaceTokenizerVocabSize {
			return nil, fmt.Errorf("%w: tokenizer.json vocab id %d is out of bounds", errs.ErrInvalidArgument, id)
		}
		if _, dup := idToToken[id]; dup {
			return nil, fmt.Errorf("%w: tokenizer.json vocab id %d is duplicated", errs.ErrInvalidArgument, id)
		}
		idToToken[id] = token
	}
	hasUNK := false
	var unkID int64
	if parsed.Model.UnkToken != nil {
		id, ok := vocab[*parsed.Model.UnkToken]
		if !ok {
			return nil, fmt.Errorf("%w: tokenizer.json unk_token is not in vocab", errs.ErrInvalidArgument)
		}
		hasUNK, unkID = true, id
	}

	merges := make(map[[2]string]int, len(parsed.Model.Merges))
	for rank, rawMerge := range parsed.Model.Merges {
		left, right, err := parseHFMerge(rawMerge)
		if err != nil {
			return nil, err
		}
		if _, ok := vocab[left]; !ok {
			return nil, fmt.Errorf("%w: tokenizer.json merge %d left symbol is not in vocab", errs.ErrInvalidArgument, rank)
		}
		if _, ok := vocab[right]; !ok {
			return nil, fmt.Errorf("%w: tokenizer.json merge %d right symbol is not in vocab", errs.ErrInvalidArgument, rank)
		}
		if _, ok := vocab[left+right]; !ok {
			return nil, fmt.Errorf("%w: tokenizer.json merge %d result is not in vocab", errs.ErrInvalidArgument, rank)
		}
		pair := [2]string{left, right}
		if _, dup := merges[pair]; dup {
			return nil, fmt.Errorf("%w: tokenizer.json merge %d duplicates an earlier pair", errs.ErrInvalidArgument, rank)
		}
		merges[pair] = rank
	}

	special := make(map[string]int64)
	specialByID := make(map[int64]string)
	if len(parsed.AddedTokens) > maxAddedTokens {
		return nil, fmt.Errorf("%w: tokenizer.json added token count %d exceeds limit %d", errs.ErrInvalidArgument, len(parsed.AddedTokens), maxAddedTokens)
	}
	addedByContent := make(map[string]struct{}, len(parsed.AddedTokens))
	addedByID := make(map[int64]struct{}, len(parsed.AddedTokens))
	for _, added := range parsed.AddedTokens {
		if added.Content == "" || len(added.Content) > 4096 || added.ID < 0 {
			return nil, fmt.Errorf("%w: tokenizer.json added token is invalid", errs.ErrInvalidArgument)
		}
		if added.SingleWord || added.Lstrip || added.Rstrip {
			return nil, fmt.Errorf("%w: tokenizer.json added token %q uses single_word/lstrip/rstrip semantics that are not supported", errs.ErrUnsupportedTokenizer, added.Content)
		}
		if _, dup := addedByContent[added.Content]; dup {
			return nil, fmt.Errorf("%w: tokenizer.json added token %q is duplicated", errs.ErrInvalidArgument, added.Content)
		}
		if _, dup := addedByID[added.ID]; dup {
			return nil, fmt.Errorf("%w: tokenizer.json added token id %d is duplicated", errs.ErrInvalidArgument, added.ID)
		}
		addedByContent[added.Content] = struct{}{}
		addedByID[added.ID] = struct{}{}
		if vocabID, ok := vocab[added.Content]; ok && vocabID != added.ID {
			return nil, fmt.Errorf("%w: tokenizer.json added token %q id does not match vocab id", errs.ErrInvalidArgument, added.Content)
		}
		if added.Special {
			special[added.Content] = added.ID
			specialByID[added.ID] = added.Content
		}
	}
	added := append([]hfAddedToken(nil), parsed.AddedTokens...)
	sort.Slice(added, func(i, j int) bool {
		if len(added[i].Content) != len(added[j].Content) {
			return len(added[i].Content) > len(added[j].Content)
		}
		return added[i].ID < added[j].ID
	})

	// Vocab produser tidak wajib memuat seluruh 256 simbol alfabet
	// byte: byte kontrol dan byte lead yang tidak terpakai dapat absen.
	// Encode membuang simbol awal seperti itu (semantik BPE referensi
	// tanpa unk_token), tetapi tidak pernah membuat merge yang
	// komponen/hasilnya di luar vocab — itu divalidasi di atas.
	alphabet, reverse := hfByteLevelAlphabet()
	return &HuggingFaceByteLevelTokenizer{
		vocab:        vocab,
		idToToken:    idToToken,
		merges:       merges,
		addedTokens:  added,
		special:      special,
		specialByID:  specialByID,
		stages:       stages,
		decoderByte:  decoderByte,
		hasUNK:       hasUNK,
		unkID:        unkID,
		byteAlphabet: alphabet,
		byteReverse:  reverse,
	}, nil
}
