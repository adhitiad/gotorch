package inference

import (
	"context"
	"fmt"
	"strconv"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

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

func (t *ggufTokenizer) applyMerges(ctx context.Context, units []ggufBPEUnit) ([]ggufBPEUnit, error) {
	current := units
	for _, rule := range t.merges {
		if err := checkGGUFContext(ctx); err != nil {
			return nil, err
		}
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
	return current, nil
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
