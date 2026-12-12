package data

import (
	"context"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

type hfSymbol struct {
	text       string
	start, end int64
}

type hfTextPiece struct {
	text  string
	start int64
}

type hfTextSegment struct {
	text  string
	start int64
	added *hfAddedToken
}

// Encode menerapkan pipeline tokenizer.json yang didukung parser:
// ekstraksi added token (termasuk special token) pada batas rune,
// tahap Digits bila dinyatakan, lalu ByteLevel regex dan pemetaan
// byte, lalu merge BPE berdasarkan rank. Tidak ada normalisasi dan
// tidak ada penyisipan token khusus dari post-processor (keduanya
// null pada tokenizer target). Offset yang dihasilkan adalah offset
// byte pada teks asal.
func (t *HuggingFaceByteLevelTokenizer) Encode(ctx context.Context, text string) (*Encoding, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if t == nil || t.vocab == nil {
		return nil, fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidState)
	}
	ids := make([]int64, 0)
	tokens := make([]string, 0)
	offsets := make([][2]int64, 0)
	specialMask := make([]bool, 0)
	segments, err := t.splitAddedTokens(ctx, text)
	if err != nil {
		return nil, err
	}
	for _, segment := range segments {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		if segment.added != nil {
			ids = append(ids, segment.added.ID)
			tokens = append(tokens, segment.added.Content)
			offsets = append(offsets, [2]int64{segment.start, segment.start + int64(len(segment.text))})
			specialMask = append(specialMask, segment.added.Special)
			continue
		}
		pieces := []hfTextPiece{{text: segment.text, start: segment.start}}
		for _, stage := range t.stages {
			switch stage.kind {
			case hfStageDigits:
				pieces = splitHFDigitPieces(pieces, stage.individualDigits)
			case hfStageByteLevel:
				for _, piece := range pieces {
					symbols, err := t.byteLevelPretoken(ctx, piece, stage.useRegex)
					if err != nil {
						return nil, err
					}
					for _, symbol := range symbols {
						tokenID, tokenText, emit, err := t.lookupSymbol(symbol)
						if err != nil {
							return nil, err
						}
						if !emit {
							continue
						}
						ids = append(ids, tokenID)
						tokens = append(tokens, tokenText)
						offsets = append(offsets, [2]int64{symbol.start, symbol.end})
						_, isSpecial := t.special[tokenText]
						specialMask = append(specialMask, isSpecial)
					}
				}
			}
		}
	}
	return NewEncoding(ids, tokens, offsets, specialMask)
}

// lookupSymbol memetakan simbol hasil merge ke token. Simbol yang
// tidak ada di vocab tanpa unk_token dibuang (emit=false), mengikuti
// perilaku BPE referensi untuk byte tercetak yang absen dari vocab
// produser (mis. byte kontrol tak terpakai pada tokenizer terpin).
func (t *HuggingFaceByteLevelTokenizer) lookupSymbol(symbol hfSymbol) (int64, string, bool, error) {
	if id, ok := t.vocab[symbol.text]; ok {
		return id, symbol.text, true, nil
	}
	if t.hasUNK {
		return t.unkID, t.idToToken[t.unkID], true, nil
	}
	return 0, "", false, nil
}

// EncodeBatch implements Tokenizer.
func (t *HuggingFaceByteLevelTokenizer) EncodeBatch(ctx context.Context, texts []string) ([]*Encoding, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if t == nil {
		return nil, fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidState)
	}
	encodings := make([]*Encoding, 0, len(texts))
	for position, text := range texts {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		encoding, err := t.Encode(ctx, text)
		if err != nil {
			return nil, fmt.Errorf("%w: text %d", err, position)
		}
		encodings = append(encodings, encoding)
	}
	return encodings, nil
}

// Decode menggabungkan token non-special. Token special dilewati,
// mengikuti konvensi tokenizer Go lain di paket ini (dan decode
// default library referensi). Urutan byte dari token ByteLevel
// ditafsirkan sebagai UTF-8; urutan yang tidak valid adalah error.
func (t *HuggingFaceByteLevelTokenizer) Decode(ctx context.Context, ids []int64) (string, error) {
	if err := checkContext(ctx); err != nil {
		return "", err
	}
	if t == nil || t.vocab == nil {
		return "", fmt.Errorf("%w: nil tokenizer", errs.ErrInvalidState)
	}
	var out strings.Builder
	var byteBuffer []byte
	flushBytes := func() error {
		if len(byteBuffer) == 0 {
			return nil
		}
		decoded := string(byteBuffer)
		byteBuffer = byteBuffer[:0]
		if !utf8.ValidString(decoded) {
			return fmt.Errorf("%w: decoded bytes are not valid UTF-8", errs.ErrInvalidState)
		}
		out.WriteString(decoded)
		return nil
	}
	for position, id := range ids {
		if _, isSpecial := t.specialByID[id]; isSpecial {
			if err := flushBytes(); err != nil {
				return "", err
			}
			continue
		}
		token, ok := t.idToToken[id]
		if !ok {
			return "", fmt.Errorf("%w: unknown token ID %d at position %d", errs.ErrOutOfBounds, id, position)
		}
		if !t.decoderByte {
			if err := flushBytes(); err != nil {
				return "", err
			}
			out.WriteString(token)
			continue
		}
		for _, r := range token {
			b, ok := t.byteReverse[r]
			if !ok {
				return "", fmt.Errorf("%w: token %d contains a rune outside the byte-level alphabet", errs.ErrUnsupportedTokenizer, id)
			}
			byteBuffer = append(byteBuffer, b)
		}
	}
	if err := flushBytes(); err != nil {
		return "", err
	}
	return out.String(), nil
}

// VocabSize implements Tokenizer.
func (t *HuggingFaceByteLevelTokenizer) VocabSize() int64 {
	if t == nil {
		return 0
	}
	return int64(len(t.vocab))
}

// SpecialTokens implements Tokenizer.
func (t *HuggingFaceByteLevelTokenizer) SpecialTokens() map[string]int64 {
	if t == nil {
		return nil
	}
	return appendMap(nil, t.special)
}

// ID implements Tokenizer.
func (t *HuggingFaceByteLevelTokenizer) ID(token string) int64 {
	if t == nil {
		return -1
	}
	if id, ok := t.special[token]; ok {
		return id
	}
	if id, ok := t.vocab[token]; ok {
		return id
	}
	return -1
}

// Token implements Tokenizer.
func (t *HuggingFaceByteLevelTokenizer) Token(id int64) string {
	if t == nil {
		return ""
	}
	if token, ok := t.idToToken[id]; ok {
		return token
	}
	if token, ok := t.specialByID[id]; ok {
		return token
	}
	return ""
}

func (t *HuggingFaceByteLevelTokenizer) splitAddedTokens(ctx context.Context, text string) ([]hfTextSegment, error) {
	if len(t.addedTokens) == 0 {
		return []hfTextSegment{{text: text}}, nil
	}
	// Bucket berdasarkan byte pertama: addedTokenAt sebelumnya memindai
	// seluruh daftar pada setiap posisi rune (O(text × addedTokens)).
	buckets := make(map[byte][]*hfAddedToken, len(t.addedTokens))
	for i := range t.addedTokens {
		added := &t.addedTokens[i]
		if len(added.Content) == 0 {
			continue
		}
		buckets[added.Content[0]] = append(buckets[added.Content[0]], added)
	}
	segments := make([]hfTextSegment, 0)
	segmentStart := 0
	for i := 0; i < len(text); {
		if i&4095 == 0 {
			if err := checkContext(ctx); err != nil {
				return nil, err
			}
		}
		if added := addedTokenAt(buckets, text, i); added != nil {
			if i > segmentStart {
				segments = append(segments, hfTextSegment{text: text[segmentStart:i], start: int64(segmentStart)})
			}
			segments = append(segments, hfTextSegment{
				text:  text[i : i+len(added.Content)],
				start: int64(i),
				added: added,
			})
			i += len(added.Content)
			segmentStart = i
			continue
		}
		_, width := utf8.DecodeRuneInString(text[i:])
		i += width
	}
	if segmentStart < len(text) {
		segments = append(segments, hfTextSegment{text: text[segmentStart:], start: int64(segmentStart)})
	}
	return segments, nil
}

func addedTokenAt(buckets map[byte][]*hfAddedToken, text string, index int) *hfAddedToken {
	for _, added := range buckets[text[index]] {
		if strings.HasPrefix(text[index:], added.Content) {
			return added
		}
	}
	return nil
}
