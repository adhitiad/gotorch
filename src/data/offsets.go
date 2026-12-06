package data

import "strings"

// wordSpan adalah satu kata hasil strings.Fields beserta span byte
// absolutnya [start, end) pada teks asal.
type wordSpan struct {
	word  string
	start int64
	end   int64
}

// fieldWordSpans memecah teks seperti strings.Fields tetapi juga mencatat
// span byte absolut setiap kata, sehingga offset token dapat dirujuk ke
// teks asal. Kata muncul berurutan dalam teks, jadi pencarian sekuensial
// dari kursor selalu menemukan kata yang benar.
func fieldWordSpans(text string) []wordSpan {
	words := strings.Fields(text)
	spans := make([]wordSpan, 0, len(words))
	cursor := 0
	for _, word := range words {
		idx := strings.Index(text[cursor:], word)
		if idx < 0 {
			continue
		}
		start := cursor + idx
		spans = append(spans, wordSpan{word: word, start: int64(start), end: int64(start + len(word))})
		cursor = start + len(word)
	}
	return spans
}
