package interop

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Cursor token dan parser tipe/konstanta subset StableHLO (T42.3).

type shCursor struct {
	toks []shTok
	pos  int
}

func (c *shCursor) peek() shTok {
	if c.pos >= len(c.toks) {
		return shTok{kind: shEOF}
	}
	return c.toks[c.pos]
}

func (c *shCursor) peekAt(offset int) shTok {
	if c.pos+offset >= len(c.toks) {
		return shTok{kind: shEOF}
	}
	return c.toks[c.pos+offset]
}

func (c *shCursor) next() shTok {
	tok := c.peek()
	if c.pos < len(c.toks) {
		c.pos++
	}
	return tok
}

func shInvalid(tok shTok, format string, args ...any) error {
	return fmt.Errorf("%w: StableHLO line %d: %s", errs.ErrInvalidSerialization, tok.line, fmt.Sprintf(format, args...))
}

func (c *shCursor) expectPunct(s string) error {
	tok := c.next()
	if !tok.isPunct(s) {
		return shInvalid(tok, "expected %q, got %s", s, tok.describe())
	}
	return nil
}

func (c *shCursor) acceptPunct(s string) bool {
	if c.peek().isPunct(s) {
		c.pos++
		return true
	}
	return false
}

func (c *shCursor) expectWord(s string) error {
	tok := c.next()
	if !tok.isWord(s) {
		return shInvalid(tok, "expected %q, got %s", s, tok.describe())
	}
	return nil
}

func (c *shCursor) acceptWord(s string) bool {
	if c.peek().isWord(s) {
		c.pos++
		return true
	}
	return false
}

// collectGroup mengonsumsi pasangan pembuka-penutup seimbang pada posisi
// kursor saat ini (token pembuka) dan mengembalikan token dalamnya.
func (c *shCursor) collectGroup(open, close string) ([]shTok, error) {
	start := c.peek()
	if err := c.expectPunct(open); err != nil {
		return nil, err
	}
	depth := 1
	var inner []shTok
	for {
		tok := c.next()
		if tok.kind == shEOF {
			return nil, shInvalid(start, "unterminated %q group", open)
		}
		if tok.isPunct(open) {
			depth++
		} else if tok.isPunct(close) {
			depth--
			if depth == 0 {
				return inner, nil
			}
		}
		inner = append(inner, tok)
	}
}

func (c *shCursor) skipGroup(open, close string) error {
	_, err := c.collectGroup(open, close)
	return err
}

// shType adalah tipe tensor<i...xElem> terurai. Dynamic menandai ada
// dimensi '?'/'*' (atau negatif) yang tidak didukung subset statis.
type shType struct {
	Dims    []int64
	Elem    string
	Dynamic bool
}

func (t shType) dtype() (dtype.DType, error) {
	return shElemDType(t.Elem)
}

func shElemDType(elem string) (dtype.DType, error) {
	switch elem {
	case "f32":
		return dtype.Float32, nil
	case "f64":
		return dtype.Float64, nil
	case "f16":
		return dtype.Float16, nil
	case "bf16":
		return dtype.BFloat16, nil
	case "i1":
		return dtype.Bool, nil
	case "i8":
		return dtype.Int8, nil
	case "ui8":
		return dtype.Uint8, nil
	case "i16":
		return dtype.Int16, nil
	case "ui16":
		return dtype.Uint16, nil
	case "i32":
		return dtype.Int32, nil
	case "ui32":
		return dtype.Uint32, nil
	case "i64":
		return dtype.Int64, nil
	case "ui64":
		return dtype.Uint64, nil
	default:
		return dtype.Invalid, fmt.Errorf("%w: StableHLO element type %q is unsupported", errs.ErrUnsupportedDType, elem)
	}
}

func shElemSize(elem string) (int64, error) {
	dt, err := shElemDType(elem)
	if err != nil {
		return 0, err
	}
	switch dt {
	case dtype.Float32, dtype.Int32, dtype.Uint32:
		return 4, nil
	case dtype.Float64, dtype.Int64, dtype.Uint64:
		return 8, nil
	case dtype.Float16, dtype.BFloat16, dtype.Int16, dtype.Uint16:
		return 2, nil
	default:
		return 1, nil
	}
}

func parseShType(c *shCursor) (shType, error) {
	if err := c.expectWord("tensor"); err != nil {
		return shType{}, err
	}
	if err := c.expectPunct("<"); err != nil {
		return shType{}, err
	}
	// Kumpulkan token sampai '>' penutup pada kedalaman nol.
	var items []shTok
	depth := 0
	for {
		tok := c.next()
		if tok.kind == shEOF {
			return shType{}, shInvalid(tok, "unterminated tensor type")
		}
		if tok.isPunct("<") {
			depth++
			items = append(items, tok)
			continue
		}
		if tok.isPunct(">") {
			if depth == 0 {
				break
			}
			depth--
			items = append(items, tok)
			continue
		}
		items = append(items, tok)
	}
	// Lexer meleburkan pemisah 'x' ke kata berikutnya ("x8xf32"), jadi
	// isi tipe ditafsirkan ulang sebagai satu rangkaian teks yang
	// dipisah 'x': dimensi...x<elem>. Nama elemen subset tidak
	// mengandung 'x', sehingga pemisahan ini aman untuk subset.
	var concat strings.Builder
	for _, tok := range items {
		if tok.isPunct("<") || tok.isPunct(">") {
			return shType{}, fmt.Errorf("%w: StableHLO tensor element type is not a plain element identifier", errs.ErrUnsupportedDType)
		}
		concat.WriteString(tok.text)
	}
	raw := concat.String()
	parts := strings.Split(raw, "x")
	if len(parts) == 0 || parts[len(parts)-1] == "" {
		return shType{}, shInvalid(c.peek(), "malformed tensor type %q", raw)
	}
	result := shType{Elem: parts[len(parts)-1]}
	for _, part := range parts[:len(parts)-1] {
		if part == "" {
			return shType{}, shInvalid(c.peek(), "malformed tensor type %q", raw)
		}
		if part == "?" || part == "*" {
			result.Dynamic = true
			result.Dims = append(result.Dims, -1)
			continue
		}
		v, err := strconv.ParseInt(part, 10, 64)
		if err != nil || v < 0 {
			result.Dynamic = true
			result.Dims = append(result.Dims, -1)
			continue
		}
		result.Dims = append(result.Dims, v)
	}
	return result, nil
}

// parseShTypeList membaca daftar tipe: "(t1, t2, ...)" bila diawali '(',
// atau satu tipe tunggal. Atribut hasil per-tipe ({...}) dilewati.
func parseShTypeList(c *shCursor) ([]shType, error) {
	if !c.peek().isPunct("(") {
		typ, err := parseShType(c)
		if err != nil {
			return nil, err
		}
		return []shType{typ}, nil
	}
	c.next()
	var types []shType
	for {
		if c.acceptPunct(")") {
			break
		}
		typ, err := parseShType(c)
		if err != nil {
			return nil, err
		}
		if c.peek().isPunct("{") {
			if err := c.skipGroup("{", "}"); err != nil {
				return nil, err
			}
		}
		types = append(types, typ)
		if c.acceptPunct(",") {
			continue
		}
		if err := c.expectPunct(")"); err != nil {
			return nil, err
		}
		break
	}
	return types, nil
}

// parseShTypeSig membaca ": <types> -> <type>" (atau ": <type>") pada
// akhir op dan mengembalikan tipe input dan tipe output tunggal.
func parseShTypeSig(c *shCursor) ([]shType, shType, error) {
	if err := c.expectPunct(":"); err != nil {
		return nil, shType{}, err
	}
	inputs, err := parseShTypeList(c)
	if err != nil {
		return nil, shType{}, err
	}
	if c.peek().kind != shArrow {
		if len(inputs) != 1 {
			return nil, shType{}, shInvalid(c.peek(), "expected '->' after operand types")
		}
		return inputs, inputs[0], nil
	}
	c.next()
	outputs, err := parseShTypeList(c)
	if err != nil {
		return nil, shType{}, err
	}
	if len(outputs) != 1 {
		return nil, shType{}, fmt.Errorf("%w: StableHLO op with %d results is outside the single-result subset", errs.ErrUnsupportedOperation, len(outputs))
	}
	return inputs, outputs[0], nil
}

// parseDenseValues membaca nilai setelah kata kunci dense: string hex,
// daftar bersarang angka, atau skalar angka.
func parseDenseValues(c *shCursor) (nums []string, hexText string, isHex bool, err error) {
	if err := c.expectWord("dense"); err != nil {
		return nil, "", false, err
	}
	if err := c.expectPunct("<"); err != nil {
		return nil, "", false, err
	}
	if c.peek().kind == shString {
		hexText = c.next().text
		if err := c.expectPunct(">"); err != nil {
			return nil, "", false, err
		}
		return nil, hexText, true, nil
	}
	var walk func() error
	walk = func() error {
		if c.acceptPunct("[") {
			for {
				if c.acceptPunct("]") {
					return nil
				}
				if err := walk(); err != nil {
					return err
				}
				c.acceptPunct(",")
			}
		}
		tok := c.peek()
		if tok.kind == shNumber || tok.isWord("true") || tok.isWord("false") || tok.isWord("inf") {
			nums = append(nums, c.next().text)
			return nil
		}
		return shInvalid(tok, "unsupported dense element %s", tok.describe())
	}
	if err := walk(); err != nil {
		return nil, "", false, err
	}
	if err := c.expectPunct(">"); err != nil {
		return nil, "", false, err
	}
	return nums, "", false, nil
}
