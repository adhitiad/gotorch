package data

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func decodeHFTokenizerJSON(data []byte, target any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return fmt.Errorf("%w: malformed tokenizer.json: %v", errs.ErrInvalidSerialization, err)
	}
	if err := decoder.Decode(&struct{}{}); err == nil {
		return fmt.Errorf("%w: trailing tokenizer.json content", errs.ErrInvalidSerialization)
	} else if err != io.EOF {
		return fmt.Errorf("%w: trailing tokenizer.json content", errs.ErrInvalidSerialization)
	}
	return nil
}

func parseHFDecoder(raw json.RawMessage) (bool, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return false, nil
	}
	if bytes.Equal(trimmed, []byte("null")) {
		return false, nil
	}
	var decoder hfPreTokenizerJSON
	if err := decodeHFTokenizerJSON(raw, &decoder); err != nil {
		return false, err
	}
	if decoder.Type != "ByteLevel" {
		return false, fmt.Errorf("%w: tokenizer.json decoder type %q is not supported, want ByteLevel", errs.ErrUnsupportedTokenizer, decoder.Type)
	}
	return true, nil
}

func parseHFPreTokenizerStages(raw json.RawMessage) ([]hfPreStage, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil, fmt.Errorf("%w: tokenizer.json requires a ByteLevel pre-tokenizer", errs.ErrUnsupportedTokenizer)
	}
	var component hfPreTokenizerJSON
	if err := decodeHFTokenizerJSON(raw, &component); err != nil {
		return nil, err
	}
	switch component.Type {
	case "ByteLevel":
		stage, err := hfByteLevelStage(component)
		if err != nil {
			return nil, err
		}
		return []hfPreStage{stage}, nil
	case "Digits":
		return nil, fmt.Errorf("%w: tokenizer.json Digits pre-tokenizer must be combined with ByteLevel", errs.ErrUnsupportedTokenizer)
	case "Sequence":
		if len(component.Pretokenizers) == 0 {
			return nil, fmt.Errorf("%w: tokenizer.json pre-tokenizer Sequence is empty", errs.ErrUnsupportedTokenizer)
		}
		var stages []hfPreStage
		for _, rawComponent := range component.Pretokenizers {
			subComponent, err := decodeHFPreTokenizerComponent(rawComponent)
			if err != nil {
				return nil, err
			}
			switch subComponent.Type {
			case "Digits":
				individual := true
				if subComponent.IndividualDigits != nil {
					individual = *subComponent.IndividualDigits
				}
				stages = append(stages, hfPreStage{kind: hfStageDigits, individualDigits: individual})
			case "ByteLevel":
				stage, err := hfByteLevelStage(subComponent)
				if err != nil {
					return nil, err
				}
				stages = append(stages, stage)
			default:
				return nil, fmt.Errorf("%w: tokenizer.json pre-tokenizer component %q is not supported", errs.ErrUnsupportedTokenizer, subComponent.Type)
			}
		}
		return validateHFStageOrder(stages)
	default:
		return nil, fmt.Errorf("%w: tokenizer.json pre-tokenizer type %q is not supported", errs.ErrUnsupportedTokenizer, component.Type)
	}
}

func decodeHFPreTokenizerComponent(raw json.RawMessage) (hfPreTokenizerJSON, error) {
	var component hfPreTokenizerJSON
	if err := decodeHFTokenizerJSON(raw, &component); err != nil {
		return hfPreTokenizerJSON{}, err
	}
	return component, nil
}

func hfByteLevelStage(component hfPreTokenizerJSON) (hfPreStage, error) {
	if component.AddPrefixSpace != nil && *component.AddPrefixSpace {
		return hfPreStage{}, fmt.Errorf("%w: tokenizer.json ByteLevel add_prefix_space=true is not supported", errs.ErrUnsupportedTokenizer)
	}
	useRegex := true
	if component.UseRegex != nil {
		useRegex = *component.UseRegex
	}
	if len(component.Alphabet) > 0 {
		alphabet, _ := hfByteLevelAlphabet()
		seen := make(map[rune]struct{}, len(component.Alphabet))
		for _, symbol := range component.Alphabet {
			runes := []rune(symbol)
			if len(runes) != 1 {
				return hfPreStage{}, fmt.Errorf("%w: tokenizer.json ByteLevel alphabet entry is not a single rune", errs.ErrInvalidArgument)
			}
			seen[runes[0]] = struct{}{}
		}
		if len(seen) != 256 {
			return hfPreStage{}, fmt.Errorf("%w: tokenizer.json ByteLevel alphabet must contain 256 symbols", errs.ErrInvalidArgument)
		}
		for _, required := range alphabet {
			if _, ok := seen[required]; !ok {
				return hfPreStage{}, fmt.Errorf("%w: tokenizer.json ByteLevel alphabet does not match the canonical byte alphabet", errs.ErrInvalidArgument)
			}
		}
	}
	return hfPreStage{kind: hfStageByteLevel, useRegex: useRegex}, nil
}

func validateHFStageOrder(stages []hfPreStage) ([]hfPreStage, error) {
	digitsAt := -1
	byteLevelAt := -1
	for i, stage := range stages {
		switch stage.kind {
		case hfStageDigits:
			if digitsAt >= 0 {
				return nil, fmt.Errorf("%w: tokenizer.json pre-tokenizer repeats Digits", errs.ErrUnsupportedTokenizer)
			}
			digitsAt = i
		case hfStageByteLevel:
			if byteLevelAt >= 0 {
				return nil, fmt.Errorf("%w: tokenizer.json pre-tokenizer repeats ByteLevel", errs.ErrUnsupportedTokenizer)
			}
			byteLevelAt = i
		}
	}
	if byteLevelAt < 0 {
		return nil, fmt.Errorf("%w: tokenizer.json pre-tokenizer requires ByteLevel", errs.ErrUnsupportedTokenizer)
	}
	if digitsAt > byteLevelAt {
		return nil, fmt.Errorf("%w: tokenizer.json Digits after ByteLevel is not supported by this parser", errs.ErrUnsupportedTokenizer)
	}
	return stages, nil
}

func parseHFMerge(raw json.RawMessage) (string, string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return "", "", fmt.Errorf("%w: tokenizer.json merge entry is empty", errs.ErrInvalidArgument)
	}
	switch trimmed[0] {
	case '"':
		var pair string
		if err := decodeHFTokenizerJSON(raw, &pair); err != nil {
			return "", "", err
		}
		left, right, found := strings.Cut(pair, " ")
		if !found || left == "" || right == "" || strings.Contains(right, " ") {
			return "", "", fmt.Errorf("%w: tokenizer.json merge %q is not a symbol pair", errs.ErrInvalidArgument, pair)
		}
		return left, right, nil
	case '[':
		var pair []string
		if err := decodeHFTokenizerJSON(raw, &pair); err != nil {
			return "", "", err
		}
		if len(pair) != 2 || pair[0] == "" || pair[1] == "" {
			return "", "", fmt.Errorf("%w: tokenizer.json merge array is not a symbol pair", errs.ErrInvalidArgument)
		}
		return pair[0], pair[1], nil
	case '{':
		var object map[string]string
		if err := decodeHFTokenizerJSON(raw, &object); err != nil {
			return "", "", err
		}
		left, hasLeft := object["lhs"]
		right, hasRight := object["rhs"]
		if !hasLeft {
			left, hasLeft = object["left"]
		}
		if !hasRight {
			right, hasRight = object["right"]
		}
		if !hasLeft || !hasRight || left == "" || right == "" {
			return "", "", fmt.Errorf("%w: tokenizer.json merge object is not a symbol pair", errs.ErrInvalidArgument)
		}
		return left, right, nil
	default:
		return "", "", fmt.Errorf("%w: tokenizer.json merge entry has an unsupported shape", errs.ErrInvalidArgument)
	}
}

// hfByteLevelAlphabet membangun pemetaan byte→rune kanonik GPT-2:
// byte tercetak memetakan ke dirinya sendiri, byte sisanya ke rune
// mulai 256 secara berurutan.
func hfByteLevelAlphabet() ([256]rune, map[rune]byte) {
	var alphabet [256]rune
	var assigned [256]bool
	ranges := [][2]int{{33, 126}, {161, 172}, {174, 255}}
	for _, r := range ranges {
		for b := r[0]; b <= r[1]; b++ {
			alphabet[b] = rune(b)
			assigned[b] = true
		}
	}
	next := 0
	for b := 0; b < 256; b++ {
		if !assigned[b] {
			alphabet[b] = rune(256 + next)
			next++
		}
	}
	reverse := make(map[rune]byte, 256)
	for b, r := range alphabet {
		reverse[r] = byte(b)
	}
	return alphabet, reverse
}
