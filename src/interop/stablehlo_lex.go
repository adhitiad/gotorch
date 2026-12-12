package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Lexer teks MLIR/StableHLO subset T42.3. Tokenisasi sengaja sempit:
// kata, nilai SSA (%x), nama fungsi (@f), label blok (^bb0), string,
// angka (termasuk hex dan negatif), tanda baca, dan panah ->.
// Komentar // dibuang. String didekode dengan unescape dasar.

type shTokKind int

const (
	shEOF shTokKind = iota
	shWord
	shValue
	shTokFunc
	shBlock
	shString
	shNumber
	shPunct
	shArrow
)

type shTok struct {
	kind shTokKind
	text string
	line int
}

func (t shTok) isPunct(s string) bool { return t.kind == shPunct && t.text == s }
func (t shTok) isWord(s string) bool  { return t.kind == shWord && t.text == s }
func (t shTok) describe() string {
	if t.kind == shEOF {
		return "end of input"
	}
	return fmt.Sprintf("%q (line %d)", t.text, t.line)
}

type shLexer struct {
	data []byte
	pos  int
	line int
}

func lexStableHLO(data []byte, limits ONNXLimits) ([]shTok, error) {
	lx := &shLexer{data: data, line: 1}
	var toks []shTok
	maxToks := limits.MaxNodes * 128
	for {
		tok, err := lx.next()
		if err != nil {
			return nil, err
		}
		if tok.kind == shEOF {
			break
		}
		toks = append(toks, tok)
		if len(toks) > maxToks {
			return nil, resourceCountLimit("stablehlo_tokens", len(toks), maxToks)
		}
	}
	return toks, nil
}

func (lx *shLexer) errf(format string, args ...any) error {
	return fmt.Errorf("%w: StableHLO line %d: %s", errs.ErrInvalidSerialization, lx.line, fmt.Sprintf(format, args...))
}

func isShDigit(c byte) bool { return c >= '0' && c <= '9' }
func isShWordStart(c byte) bool {
	return c == '_' || c == '$' || c == '.' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}
func isShWordChar(c byte) bool {
	return isShWordStart(c) || isShDigit(c)
}

func (lx *shLexer) skipSpace() error {
	for lx.pos < len(lx.data) {
		c := lx.data[lx.pos]
		if c == '\n' {
			lx.line++
			lx.pos++
			continue
		}
		if c == ' ' || c == '\t' || c == '\r' {
			lx.pos++
			continue
		}
		if c == '/' && lx.pos+1 < len(lx.data) && lx.data[lx.pos+1] == '/' {
			for lx.pos < len(lx.data) && lx.data[lx.pos] != '\n' {
				lx.pos++
			}
			continue
		}
		return nil
	}
	return nil
}

func (lx *shLexer) readSigilName() string {
	start := lx.pos
	for lx.pos < len(lx.data) {
		c := lx.data[lx.pos]
		if isShWordChar(c) {
			lx.pos++
			continue
		}
		if c == '-' && lx.pos+1 < len(lx.data) && isShWordChar(lx.data[lx.pos+1]) {
			lx.pos++
			continue
		}
		break
	}
	return string(lx.data[start:lx.pos])
}

func (lx *shLexer) readString() (string, error) {
	// lx.pos berada pada '"' pembuka.
	lx.pos++
	var sb strings.Builder
	for lx.pos < len(lx.data) {
		c := lx.data[lx.pos]
		lx.pos++
		switch c {
		case '"':
			return sb.String(), nil
		case '\\':
			if lx.pos >= len(lx.data) {
				return "", lx.errf("unterminated string escape")
			}
			esc := lx.data[lx.pos]
			lx.pos++
			switch esc {
			case 'n':
				sb.WriteByte('\n')
			case 't':
				sb.WriteByte('\t')
			case 'r':
				sb.WriteByte('\r')
			case '"':
				sb.WriteByte('"')
			case '\\':
				sb.WriteByte('\\')
			default:
				sb.WriteByte(esc)
			}
		case '\n':
			lx.line++
			sb.WriteByte(c)
		default:
			sb.WriteByte(c)
		}
	}
	return "", lx.errf("unterminated string")
}

func (lx *shLexer) readNumber() string {
	start := lx.pos
	if lx.pos < len(lx.data) && lx.data[lx.pos] == '-' {
		lx.pos++
	}
	if lx.pos+1 < len(lx.data) && lx.data[lx.pos] == '0' && (lx.data[lx.pos+1] == 'x' || lx.data[lx.pos+1] == 'X') {
		lx.pos += 2
		for lx.pos < len(lx.data) {
			c := lx.data[lx.pos]
			if isShDigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') {
				lx.pos++
				continue
			}
			break
		}
		return string(lx.data[start:lx.pos])
	}
	for lx.pos < len(lx.data) && isShDigit(lx.data[lx.pos]) {
		lx.pos++
	}
	if lx.pos < len(lx.data) && lx.data[lx.pos] == '.' {
		lx.pos++
		for lx.pos < len(lx.data) && isShDigit(lx.data[lx.pos]) {
			lx.pos++
		}
	}
	if lx.pos < len(lx.data) && (lx.data[lx.pos] == 'e' || lx.data[lx.pos] == 'E') {
		save := lx.pos
		lx.pos++
		if lx.pos < len(lx.data) && (lx.data[lx.pos] == '+' || lx.data[lx.pos] == '-') {
			lx.pos++
		}
		digits := 0
		for lx.pos < len(lx.data) && isShDigit(lx.data[lx.pos]) {
			lx.pos++
			digits++
		}
		if digits == 0 {
			lx.pos = save
		}
	}
	return string(lx.data[start:lx.pos])
}

func (lx *shLexer) next() (shTok, error) {
	if err := lx.skipSpace(); err != nil {
		return shTok{}, err
	}
	line := lx.line
	if lx.pos >= len(lx.data) {
		return shTok{kind: shEOF, line: line}, nil
	}
	c := lx.data[lx.pos]
	switch {
	case c == '"':
		text, err := lx.readString()
		if err != nil {
			return shTok{}, err
		}
		return shTok{kind: shString, text: text, line: line}, nil
	case c == '%':
		lx.pos++
		if lx.pos < len(lx.data) && lx.data[lx.pos] == '"' {
			text, err := lx.readString()
			if err != nil {
				return shTok{}, err
			}
			return shTok{kind: shValue, text: text, line: line}, nil
		}
		text := lx.readSigilName()
		if text == "" {
			return shTok{}, lx.errf("expected SSA value name after '%%'")
		}
		return shTok{kind: shValue, text: text, line: line}, nil
	case c == '@':
		lx.pos++
		if lx.pos < len(lx.data) && lx.data[lx.pos] == '"' {
			text, err := lx.readString()
			if err != nil {
				return shTok{}, err
			}
			return shTok{kind: shTokFunc, text: text, line: line}, nil
		}
		text := lx.readSigilName()
		if text == "" {
			return shTok{}, lx.errf("expected function name after '@'")
		}
		return shTok{kind: shTokFunc, text: text, line: line}, nil
	case c == '^':
		lx.pos++
		text := lx.readSigilName()
		if text == "" {
			return shTok{}, lx.errf("expected block name after '^'")
		}
		return shTok{kind: shBlock, text: text, line: line}, nil
	case c == '-' && lx.pos+1 < len(lx.data) && lx.data[lx.pos+1] == '>':
		lx.pos += 2
		return shTok{kind: shArrow, text: "->", line: line}, nil
	case c == '-' && lx.pos+1 < len(lx.data) && isShDigit(lx.data[lx.pos+1]):
		return shTok{kind: shNumber, text: lx.readNumber(), line: line}, nil
	case isShDigit(c):
		return shTok{kind: shNumber, text: lx.readNumber(), line: line}, nil
	case c == '#':
		lx.pos++
		text := lx.readSigilName()
		if text == "" {
			return shTok{}, lx.errf("expected attribute name after '#'")
		}
		return shTok{kind: shWord, text: "#" + text, line: line}, nil
	case isShWordStart(c):
		start := lx.pos
		for lx.pos < len(lx.data) {
			ch := lx.data[lx.pos]
			if isShWordChar(ch) {
				lx.pos++
				continue
			}
			if ch == '-' && lx.pos+1 < len(lx.data) && isShWordChar(lx.data[lx.pos+1]) {
				lx.pos++
				continue
			}
			break
		}
		return shTok{kind: shWord, text: string(lx.data[start:lx.pos]), line: line}, nil
	default:
		lx.pos++
		return shTok{kind: shPunct, text: string(c), line: line}, nil
	}
}
