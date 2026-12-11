package data

import (
	"context"
	"math"
	"unicode"
)

func splitHFDigitPieces(pieces []hfTextPiece, individual bool) []hfTextPiece {
	result := make([]hfTextPiece, 0, len(pieces))
	for _, piece := range pieces {
		if piece.text == "" {
			continue
		}
		runStart := 0
		runIsDigit := false
		first := true
		flush := func(end int) {
			if runStart < end {
				result = append(result, hfTextPiece{text: piece.text[runStart:end], start: piece.start + int64(runStart)})
			}
		}
		for byteIndex, r := range piece.text {
			isDigit := unicode.IsDigit(r)
			if first {
				runStart, runIsDigit, first = byteIndex, isDigit, false
				continue
			}
			if individual && isDigit {
				flush(byteIndex)
				width := len(string(r))
				result = append(result, hfTextPiece{text: piece.text[byteIndex : byteIndex+width], start: piece.start + int64(byteIndex)})
				runStart = byteIndex + width
				runIsDigit = false
				continue
			}
			if isDigit != runIsDigit {
				flush(byteIndex)
				runStart, runIsDigit = byteIndex, isDigit
			}
		}
		flush(len(piece.text))
	}
	return result
}

func (t *HuggingFaceByteLevelTokenizer) byteLevelPretoken(ctx context.Context, piece hfTextPiece, useRegex bool) ([]hfSymbol, error) {
	subSpans := [][2]int64{{0, int64(len(piece.text))}}
	if useRegex {
		subSpans = splitHFByteLevelRegex(piece.text)
	}
	var symbols []hfSymbol
	for _, span := range subSpans {
		sub := piece.text[span[0]:span[1]]
		base := piece.start + span[0]
		byteSymbols := make([]hfSymbol, 0, len(sub))
		for i := 0; i < len(sub); i++ {
			byteSymbols = append(byteSymbols, hfSymbol{
				text:  string(t.byteAlphabet[sub[i]]),
				start: base + int64(i),
				end:   base + int64(i) + 1,
			})
		}
		merged, err := t.applyHFBPE(ctx, byteSymbols)
		if err != nil {
			return nil, err
		}
		symbols = append(symbols, merged...)
	}
	return symbols, nil
}

func (t *HuggingFaceByteLevelTokenizer) applyHFBPE(ctx context.Context, symbols []hfSymbol) ([]hfSymbol, error) {
	current := append([]hfSymbol(nil), symbols...)
	for len(current) >= 2 {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		bestRank := math.MaxInt
		bestLeft := -1
		for i := 0; i+1 < len(current); i++ {
			rank, ok := t.merges[[2]string{current[i].text, current[i+1].text}]
			if ok && rank < bestRank {
				bestRank, bestLeft = rank, i
			}
		}
		if bestLeft < 0 {
			break
		}
		leftText := current[bestLeft].text
		rightText := current[bestLeft+1].text
		next := make([]hfSymbol, 0, len(current))
		for i := 0; i < len(current); i++ {
			if i+1 < len(current) && current[i].text == leftText && current[i+1].text == rightText {
				next = append(next, hfSymbol{text: leftText + rightText, start: current[i].start, end: current[i+1].end})
				i++
				continue
			}
			next = append(next, current[i])
		}
		current = next
	}
	return current, nil
}

// splitHFByteLevelRegex memecah teks menurut pola GPT-2 yang dipakai
// pre-tokenizer ByteLevel HF:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//
// Kontraksi hanya huruf kecil; pola tidak mendukung lookahead RE2,
// sehingga aturan whitespace ditangani secara prosedural dengan
// ekuivalensi backtracking regex: run whitespace yang diikuti
// non-whitespace kehilangan satu karakter terakhirnya bila panjangnya
// lebih dari satu (kecuali keseluruhan run berada di akhir teks).
func splitHFByteLevelRegex(text string) [][2]int64 {
	runes := make([]rune, 0, len(text))
	byteIndex := make([]int, 0, len(text)+1)
	for index, r := range text {
		byteIndex = append(byteIndex, index)
		runes = append(runes, r)
	}
	byteIndex = append(byteIndex, len(text))
	n := len(runes)
	spans := make([][2]int64, 0)
	emit := func(startRune, endRune int) {
		if startRune < endRune {
			spans = append(spans, [2]int64{int64(byteIndex[startRune]), int64(byteIndex[endRune])})
		}
	}
	contractSuffixes := []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}
	i := 0
	for i < n {
		start := i
		if consumed := hfContractionLength(runes, i, contractSuffixes); consumed > 0 {
			i += consumed
			emit(start, i)
			continue
		}
		j := i
		if runes[j] == ' ' {
			j++
		}
		if j < n && unicode.IsLetter(runes[j]) {
			k := j
			for k < n && unicode.IsLetter(runes[k]) {
				k++
			}
			i = k
			emit(start, i)
			continue
		}
		if j < n && unicode.IsNumber(runes[j]) {
			k := j
			for k < n && unicode.IsNumber(runes[k]) {
				k++
			}
			i = k
			emit(start, i)
			continue
		}
		if j < n && !unicode.IsSpace(runes[j]) {
			k := j
			for k < n && !unicode.IsSpace(runes[k]) && !unicode.IsLetter(runes[k]) && !unicode.IsNumber(runes[k]) {
				k++
			}
			i = k
			emit(start, i)
			continue
		}
		// Run whitespace biasa.
		k := i
		for k < n && unicode.IsSpace(runes[k]) {
			k++
		}
		end := k
		if k < n && k-i > 1 {
			end = k - 1
		}
		i = end
		emit(start, i)
	}
	return spans
}

func hfContractionLength(runes []rune, start int, suffixes []string) int {
	if runes[start] != '\'' {
		return 0
	}
	for _, suffix := range suffixes {
		suffixRunes := []rune(suffix)
		if start+len(suffixRunes) > len(runes) {
			continue
		}
		match := true
		for offset, expected := range suffixRunes {
			if runes[start+offset] != expected {
				match = false
				break
			}
		}
		if match {
			return len(suffixRunes)
		}
	}
	return 0
}
