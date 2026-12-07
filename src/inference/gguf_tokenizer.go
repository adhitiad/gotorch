// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mengimplementasikan
// tokenizer GGUF yang terikat pada metadata artefak (T14.4/T14.6):
//
//   - mode byte-BPE (gaya GPT-2): setiap byte UTF-8 dipetakan melalui
//     tabel byte-to-unicode, merge diterapkan menurut peringkat daftar
//     tokenizer.ggml.merges;
//   - mode SPM (model "llama"): teks dinormalisasi dengan awalan dan
//     penggantian spasi menjadi "▁", rune tak dikenal memakai token
//     byte-fallback <0xXX> bila tersedia.
//
// Token khusus yang dinyatakan metadata dipisahkan sebelum encoding
// satuan biasa dan dilewati saat decoding, mengikuti kontrak tokenizer
// paket data.
package inference

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

// ggufTokenizerMode mengidentifikasi dialek encoding tokenizer GGUF.
type ggufTokenizerMode int

const (
	ggufTokenizerByteBPE ggufTokenizerMode = iota + 1
	ggufTokenizerSPM
)

type ggufMergeRule struct {
	left, right string
	rank        int
}

type ggufMergedRule struct {
	left, right, merged int64
}

// ggufBytesToUnicodeTable membangun tabel pemetaan byte GPT-2 standar:
// byte tercetak memetakan ke codepoint yang sama, sisanya ke 256+n.
func ggufBytesToUnicodeTable() [256]rune {
	var table [256]rune
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255) {
			table[b] = rune(b)
		} else {
			table[b] = rune(256 + n)
			n++
		}
	}
	return table
}

// ggufTokenizer adalah implementasi data.Tokenizer dari metadata GGUF.
type ggufTokenizer struct {
	mode          ggufTokenizerMode
	vocab         map[string]int64
	idToToken     []string
	merges        []ggufMergedRule
	specialByName map[string]int64
	specialName   map[string]string // token string -> nama spesial
	unkID         int64
	byteTable     [256]rune
	unicodeToByte map[rune]byte
}

var _ data.Tokenizer = (*ggufTokenizer)(nil)

// newGGUFTokenizer membangun tokenizer dari token, merge mentah, dan
// special token yang sudah diparsing ketat oleh loader.
func newGGUFTokenizer(mode ggufTokenizerMode, tokens []string, merges []ggufMergeRule, specials map[string]int64) (*ggufTokenizer, error) {
	vocab := make(map[string]int64, len(tokens))
	for i, token := range tokens {
		if _, dup := vocab[token]; dup {
			return nil, fmt.Errorf("%w: duplicate GGUF tokenizer token %q at index %d", errs.ErrUnsupportedTokenizer, token, i)
		}
		vocab[token] = int64(i)
	}

	// Urutkan aturan menurut peringkatnya sebelum validasi berurutan.
	ordered := append([]ggufMergeRule(nil), merges...)
	sort.SliceStable(ordered, func(i, j int) bool { return ordered[i].rank < ordered[j].rank })
	merged := make([]ggufMergedRule, 0, len(ordered))
	for i, rule := range ordered {
		leftID, ok := vocab[rule.left]
		if !ok {
			return nil, fmt.Errorf("%w: GGUF merge rule %d left token %q is not in vocabulary", errs.ErrUnsupportedTokenizer, i, rule.left)
		}
		rightID, ok := vocab[rule.right]
		if !ok {
			return nil, fmt.Errorf("%w: GGUF merge rule %d right token %q is not in vocabulary", errs.ErrUnsupportedTokenizer, i, rule.right)
		}
		mergedID, ok := vocab[rule.left+rule.right]
		if !ok {
			return nil, fmt.Errorf("%w: GGUF merge rule %d merged token %q is not in vocabulary", errs.ErrUnsupportedTokenizer, i, rule.left+rule.right)
		}
		merged = append(merged, ggufMergedRule{left: leftID, right: rightID, merged: mergedID})
	}

	tok := &ggufTokenizer{
		mode:          mode,
		vocab:         vocab,
		idToToken:     append([]string(nil), tokens...),
		merges:        merged,
		specialByName: make(map[string]int64, len(specials)),
		specialName:   make(map[string]string, len(specials)),
		unkID:         -1,
	}
	for name, id := range specials {
		tok.specialByName[name] = id
		// Token spesial kosong tidak dapat dipakai untuk pemisahan teks;
		// jangan daftarkan agar splitSpecials tidak berputar tanpa maju.
		if tokens[id] != "" {
			tok.specialName[tokens[id]] = name
		}
	}
	if id, ok := specials["unk_token"]; ok {
		tok.unkID = id
	}

	if mode == ggufTokenizerByteBPE {
		tok.byteTable = ggufBytesToUnicodeTable()
		tok.unicodeToByte = make(map[rune]byte, 256)
		for b, r := range tok.byteTable {
			if _, exists := vocab[string(r)]; !exists {
				return nil, fmt.Errorf("%w: vocab is not a GPT-2 byte-level vocabulary (missing byte mapping for byte %d)", errs.ErrUnsupportedTokenizer, b)
			}
			tok.unicodeToByte[r] = byte(b)
		}
	}
	return tok, nil
}

// Encode implements data.Tokenizer.
func (t *ggufTokenizer) Encode(ctx context.Context, text string) (*data.Encoding, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil GGUF tokenizer", errs.ErrInvalidState)
	}
	if err := checkGGUFContext(ctx); err != nil {
		return nil, err
	}
	if len(text) == 0 {
		return data.NewEncoding(nil, nil, nil, nil)
	}
	ids := make([]int64, 0, len(text))
	tokens := make([]string, 0, len(text))
	offsets := make([][2]int64, 0, len(text))
	mask := make([]bool, 0, len(text))

	for _, segment := range t.splitSpecials(text) {
		if segment.special {
			ids = append(ids, segment.id)
			tokens = append(tokens, t.idToToken[segment.id])
			offsets = append(offsets, [2]int64{segment.start, segment.end})
			mask = append(mask, true)
			continue
		}
		units := t.initialUnits(segment.text, segment.start)
		units = t.applyMerges(units)
		for _, unit := range units {
			ids = append(ids, unit.id)
			tokens = append(tokens, t.idToToken[unit.id])
			offsets = append(offsets, [2]int64{unit.start, unit.end})
			mask = append(mask, false)
		}
	}
	return data.NewEncoding(ids, tokens, offsets, mask)
}

// EncodeBatch implements data.Tokenizer.
func (t *ggufTokenizer) EncodeBatch(ctx context.Context, texts []string) ([]*data.Encoding, error) {
	encodings := make([]*data.Encoding, 0, len(texts))
	for _, text := range texts {
		enc, err := t.Encode(ctx, text)
		if err != nil {
			return nil, err
		}
		encodings = append(encodings, enc)
	}
	return encodings, nil
}

// Decode implements data.Tokenizer.
func (t *ggufTokenizer) Decode(ctx context.Context, ids []int64) (string, error) {
	if t == nil {
		return "", fmt.Errorf("%w: nil GGUF tokenizer", errs.ErrInvalidState)
	}
	if err := checkGGUFContext(ctx); err != nil {
		return "", err
	}
	var buf []byte
	for _, id := range ids {
		if id < 0 || int(id) >= len(t.idToToken) {
			return "", fmt.Errorf("%w: token ID %d is out of vocabulary range", errs.ErrOutOfBounds, id)
		}
		token := t.idToToken[id]
		if _, isSpecial := t.specialName[token]; isSpecial {
			continue
		}
		switch t.mode {
		case ggufTokenizerByteBPE:
			for _, r := range token {
				if b, ok := t.unicodeToByte[r]; ok {
					buf = append(buf, b)
				} else {
					buf = append(buf, string(r)...)
				}
			}
		case ggufTokenizerSPM:
			if b, ok := parseGGUFByteFallbackToken(token); ok {
				buf = append(buf, b)
			} else {
				buf = append(buf, token...)
			}
		}
	}
	joined := string(buf)
	if t.mode == ggufTokenizerSPM {
		joined = strings.ReplaceAll(joined, "▁", " ")
		joined = strings.TrimPrefix(joined, " ")
	}
	if !utf8.ValidString(joined) {
		return "", fmt.Errorf("%w: decoded bytes are not valid UTF-8", errs.ErrInvalidState)
	}
	return joined, nil
}

// VocabSize implements data.Tokenizer.
func (t *ggufTokenizer) VocabSize() int64 { return int64(len(t.idToToken)) }

// SpecialTokens implements data.Tokenizer.
func (t *ggufTokenizer) SpecialTokens() map[string]int64 {
	out := make(map[string]int64, len(t.specialByName))
	for name, id := range t.specialByName {
		out[name] = id
	}
	return out
}

// ID implements data.Tokenizer.
func (t *ggufTokenizer) ID(token string) int64 {
	if id, ok := t.vocab[token]; ok {
		return id
	}
	return -1
}

// Token implements data.Tokenizer.
func (t *ggufTokenizer) Token(id int64) string {
	if id < 0 || int(id) >= len(t.idToToken) {
		return ""
	}
	return t.idToToken[id]
}

type ggufTextSegment struct {
	text    string
	id      int64
	special bool
	start   int64
	end     int64
}

// splitSpecials memisahkan kemunculan token-string spesial (longest match)
// dari teks biasa.
func (t *ggufTokenizer) splitSpecials(text string) []ggufTextSegment {
	if len(t.specialName) == 0 {
		return []ggufTextSegment{{text: text, start: 0, end: int64(len(text))}}
	}
	specials := make([]string, 0, len(t.specialName))
	for token := range t.specialName {
		if token == "" {
			continue
		}
		specials = append(specials, token)
	}
	sort.Slice(specials, func(i, j int) bool { return len(specials[i]) > len(specials[j]) })

	var segments []ggufTextSegment
	pos := 0
	for pos < len(text) {
		matched := ""
		for _, candidate := range specials {
			if strings.HasPrefix(text[pos:], candidate) {
				matched = candidate
				break
			}
		}
		if matched != "" {
			segments = append(segments, ggufTextSegment{
				text: matched, id: t.vocab[matched], special: true,
				start: int64(pos), end: int64(pos + len(matched)),
			})
			pos += len(matched)
			continue
		}
		next := len(text)
		for _, candidate := range specials {
			if idx := strings.Index(text[pos+1:], candidate); idx >= 0 && pos+1+idx < next {
				next = pos + 1 + idx
			}
		}
		segments = append(segments, ggufTextSegment{text: text[pos:next], start: int64(pos), end: int64(next)})
		pos = next
	}
	return segments
}

type ggufBPEUnit struct {
	id         int64
	start, end int64
}

func (t *ggufTokenizer) initialUnits(text string, base int64) []ggufBPEUnit {
	switch t.mode {
	case ggufTokenizerByteBPE:
		units := make([]ggufBPEUnit, 0, len(text))
		for i := 0; i < len(text); i++ {
			s := string(t.byteTable[text[i]])
			if id, ok := t.vocab[s]; ok {
				units = append(units, ggufBPEUnit{id: id, start: base + int64(i), end: base + int64(i) + 1})
			} else if t.unkID >= 0 {
				units = append(units, ggufBPEUnit{id: t.unkID, start: base + int64(i), end: base + int64(i) + 1})
			}
		}
		return units
	case ggufTokenizerSPM:
		type normRune struct {
			r          rune
			start, end int64
		}
		norm := []normRune{{r: '▁', start: base, end: base}}
		for byteIndex, r := range text {
			start := base + int64(byteIndex)
			end := start + int64(utf8.RuneLen(r))
			if r == ' ' {
				norm = append(norm, normRune{r: '▁', start: start, end: end})
			} else {
				norm = append(norm, normRune{r: r, start: start, end: end})
			}
		}
		units := make([]ggufBPEUnit, 0, len(norm))
		for _, nr := range norm {
			s := string(nr.r)
			if id, ok := t.vocab[s]; ok {
				units = append(units, ggufBPEUnit{id: id, start: nr.start, end: nr.end})
				continue
			}
			// Byte fallback: satu token <0xXX> per byte UTF-8.
			raw := []byte(string(nr.r))
			fallbackOK := true
			var fallbackIDs []int64
			for _, b := range raw {
				token := fmt.Sprintf("<0x%02X>", b)
				id, ok := t.vocab[token]
				if !ok {
					fallbackOK = false
					break
				}
				fallbackIDs = append(fallbackIDs, id)
			}
			if fallbackOK {
				for _, id := range fallbackIDs {
					units = append(units, ggufBPEUnit{id: id, start: nr.start, end: nr.end})
				}
			} else if t.unkID >= 0 {
				units = append(units, ggufBPEUnit{id: t.unkID, start: nr.start, end: nr.end})
			}
		}
		return units
	}
	return nil
}

func (t *ggufTokenizer) applyMerges(units []ggufBPEUnit) []ggufBPEUnit {
	current := units
	for _, rule := range t.merges {
		var next []ggufBPEUnit
		for i := 0; i < len(current); i++ {
			if i+1 < len(current) && current[i].id == rule.left && current[i+1].id == rule.right {
				next = append(next, ggufBPEUnit{id: rule.merged, start: current[i].start, end: current[i+1].end})
				i++
				continue
			}
			next = append(next, current[i])
		}
		current = next
		if len(current) < 2 {
			break
		}
	}
	return current
}

// parseGGUFByteFallbackToken mengurai token byte fallback SPM "<0xXX>".
func parseGGUFByteFallbackToken(token string) (byte, bool) {
	if len(token) != 6 || token[0] != '<' || token[1] != '0' || token[2] != 'x' || token[5] != '>' {
		return 0, false
	}
	value, err := strconv.ParseUint(token[3:5], 16, 8)
	if err != nil {
		return 0, false
	}
	return byte(value), true
}

func checkGGUFContext(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	return ctx.Err()
}
