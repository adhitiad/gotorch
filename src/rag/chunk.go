package rag

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

type span struct{ start, end int64 }

// chunkSpans memotong teks secara deterministik: jendela rune dibatasi
// MaxChunkBytes, dipersingkat ke whitespace terakhir bila dihasilkan
// potongan yang cukup besar, dan overlap antar-chunk dibatasi byte.
func chunkSpans(text string, limits IngestionLimits) ([]span, error) {
	runeOffsets := make([]int64, 0, len(text))
	for offset := range text {
		runeOffsets = append(runeOffsets, int64(offset))
	}
	runeOffsets = append(runeOffsets, int64(len(text)))
	n := len(runeOffsets) - 1
	runes := []rune(text)

	var spans []span
	start := 0
	for start < n {
		end := start
		for end < n && runeOffsets[end+1]-runeOffsets[start] <= int64(limits.MaxChunkBytes) {
			end++
		}
		if end == start { // satu rune melebihi jendela (tidak mungkin untuk UTF-8 valid, tetap aman)
			end = start + 1
		}
		if end < n {
			// Preferensikan batas whitespace dalam jendela bila potongan
			// yang dihasilkan tetap cukup besar (>= separuh jendela).
			for cand := end; cand > start; cand-- {
				isSpace := runes[cand-1] == ' ' || runes[cand-1] == '\n' || runes[cand-1] == '\t'
				if isSpace && runeOffsets[cand]-runeOffsets[start] >= int64(limits.MaxChunkBytes)/2 {
					end = cand
					break
				}
			}
		}
		spans = append(spans, span{start: runeOffsets[start], end: runeOffsets[end]})
		if len(spans) > limits.MaxChunks {
			return nil, fmt.Errorf("%w: ingestion produced more than %d chunks", errs.ErrResourceExhausted, limits.MaxChunks)
		}
		if end >= n {
			break
		}
		// Overlap: mundur dari end sebanyak ChunkOverlapBytes (dalam rune).
		next := end
		overlapBytes := int64(0)
		for next > start {
			runeBytes := runeOffsets[next] - runeOffsets[next-1]
			if overlapBytes+runeBytes > int64(limits.ChunkOverlapBytes) {
				break
			}
			overlapBytes += runeBytes
			next--
		}
		if next <= start {
			next = end
		}
		start = next
	}

	// Chunk terakhir yang terlalu kecil digabung ke pendahulunya bila
	// hasil gabungannya tetap dalam batas ukuran chunk.
	if limits.MinChunkBytes > 0 && len(spans) > 1 {
		last := spans[len(spans)-1]
		if last.end-last.start < int64(limits.MinChunkBytes) {
			prev := spans[len(spans)-2]
			if last.end-prev.start <= int64(limits.MaxChunkBytes) {
				spans[len(spans)-2].end = last.end
				spans = spans[:len(spans)-1]
			}
		}
	}
	return spans, nil
}

// TextChunk adalah satu potongan teks hasil SplitText beserta spannya.
type TextChunk struct {
	Text      string
	StartByte int64
	EndByte   int64
}

// SplitText memotong teks dengan limit ingestion yang sama seperti jalur
// Ingest, mengembalikan teks beserta span byte-nya terhadap input.
func SplitText(text string, limits IngestionLimits) ([]TextChunk, error) {
	spans, err := chunkSpans(text, limits)
	if err != nil {
		return nil, err
	}
	chunks := make([]TextChunk, len(spans))
	for i, sp := range spans {
		chunks[i] = TextChunk{Text: text[sp.start:sp.end], StartByte: sp.start, EndByte: sp.end}
	}
	return chunks, nil
}
