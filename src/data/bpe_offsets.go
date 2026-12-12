package data

import (
	"context"

	"unicode/utf8"
)

// bpeUnitSpan adalah satu unit dasar BPE dengan span byte relatifnya di
// dalam kata asal.
type bpeUnitSpan struct {
	id         int64
	start, end int64
}

// wordToUnitSpans seperti wordToUnitIDs tetapi mempertahankan span byte
// relatif setiap unit di dalam kata.
func (t *BPETokenizer) wordToUnitSpans(word string) []bpeUnitSpan {
	units := make([]bpeUnitSpan, 0, len(word))
	if t.byteLevel {
		for i := 0; i < len(word); i++ {
			if id, ok := t.vocab[string([]byte{word[i]})]; ok {
				units = append(units, bpeUnitSpan{id: id, start: int64(i), end: int64(i + 1)})
			} else if unkID, ok := t.special[UNKName]; ok {
				units = append(units, bpeUnitSpan{id: unkID, start: int64(i), end: int64(i + 1)})
			}
		}
		return units
	}
	for byteIndex, r := range word {
		s := string(r)
		width := int64(utf8.RuneLen(r))
		if id, ok := t.vocab[s]; ok {
			units = append(units, bpeUnitSpan{id: id, start: int64(byteIndex), end: int64(byteIndex) + width})
		} else if unkID, ok := t.special[UNKName]; ok {
			units = append(units, bpeUnitSpan{id: unkID, start: int64(byteIndex), end: int64(byteIndex) + width})
		}
	}
	return units
}

// applyMergesSpans menerapkan aturan merge yang sama seperti applyMerges
// sambil menggabungkan span unit yang digabung. Ctx diperiksa per aturan
// merge dan pass tanpa penggabungan tidak mengalokasikan slice baru.
func (t *BPETokenizer) applyMergesSpans(ctx context.Context, units []bpeUnitSpan) ([]bpeUnitSpan, error) {
	if len(units) < 2 || len(t.merges) == 0 {
		return units, nil
	}
	current := units
	for _, rule := range t.merges {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		next, merged := applyMergeSpansOnce(current, rule.left, rule.right, rule.id)
		if merged {
			current = next
		}
	}
	return current, nil
}

func applyMergeSpansOnce(units []bpeUnitSpan, left, right, newID int64) ([]bpeUnitSpan, bool) {
	merged := false
	for i := 0; i+1 < len(units); i++ {
		if units[i].id == left && units[i+1].id == right {
			merged = true
			break
		}
	}
	if !merged {
		return units, false
	}
	result := make([]bpeUnitSpan, 0, len(units))
	for i := 0; i < len(units); i++ {
		if i+1 < len(units) && units[i].id == left && units[i+1].id == right {
			result = append(result, bpeUnitSpan{id: newID, start: units[i].start, end: units[i+1].end})
			i++
		} else {
			result = append(result, units[i])
		}
	}
	return result, true
}
