package interop

import (
	"encoding/binary"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// parseNPYHeaderDict mengurai token subset literal dict header NPY
// tanpa mengevaluasi Python apa pun. Bentuk lain (ekspresi, nama,
// kunci asing/duplikat/hilang, escapes di luar \' \" \\) ditolak.
func parseNPYHeaderDict(header []byte, versionMajor int) (string, bool, []int64, error) {
	if versionMajor == 3 {
		if !utf8.Valid(header) {
			return "", false, nil, fmt.Errorf("%w: NPY version 3 header is not valid UTF-8", errs.ErrInvalidSerialization)
		}
	} else if !isASCIIBytes(header) {
		return "", false, nil, fmt.Errorf("%w: NPY header is not ASCII", errs.ErrInvalidSerialization)
	}
	text := string(header)
	if !strings.HasSuffix(text, "\n") {
		return "", false, nil, fmt.Errorf("%w: NPY header is not newline terminated", errs.ErrInvalidSerialization)
	}
	p := &npyDictParser{text: strings.TrimSuffix(text, "\n")}
	p.skipBlank()
	if err := p.expect('{'); err != nil {
		return "", false, nil, err
	}
	var descr string
	var fortran bool
	var dims []int64
	seen := make(map[string]struct{}, 3)
	for {
		p.skipBlank()
		if p.consume('}') {
			break
		}
		key, err := p.parseQuoted()
		if err != nil {
			return "", false, nil, err
		}
		if _, dup := seen[key]; dup {
			return "", false, nil, fmt.Errorf("%w: duplicate NPY header key %q", errs.ErrInvalidSerialization, key)
		}
		seen[key] = struct{}{}
		p.skipBlank()
		if err := p.expect(':'); err != nil {
			return "", false, nil, err
		}
		p.skipBlank()
		switch key {
		case "descr":
			value, err := p.parseQuoted()
			if err != nil {
				return "", false, nil, err
			}
			descr = value
		case "fortran_order":
			value, err := p.parseBoolWord()
			if err != nil {
				return "", false, nil, err
			}
			fortran = value
		case "shape":
			value, err := p.parseShapeTuple()
			if err != nil {
				return "", false, nil, err
			}
			dims = value
		default:
			return "", false, nil, fmt.Errorf("%w: unsupported NPY header key %q", errs.ErrUnsupportedOperation, key)
		}
		p.skipBlank()
		if p.consume(',') {
			continue
		}
		if p.consume('}') {
			break
		}
		return "", false, nil, fmt.Errorf("%w: malformed NPY header dictionary", errs.ErrInvalidSerialization)
	}
	p.skipBlank()
	if p.pos != len(p.text) {
		return "", false, nil, fmt.Errorf("%w: trailing NPY header content", errs.ErrInvalidSerialization)
	}
	for _, required := range []string{"descr", "fortran_order", "shape"} {
		if _, ok := seen[required]; !ok {
			return "", false, nil, fmt.Errorf("%w: NPY header is missing key %q", errs.ErrInvalidSerialization, required)
		}
	}
	return descr, fortran, dims, nil
}

func isASCIIBytes(data []byte) bool {
	for _, b := range data {
		if b >= 0x80 {
			return false
		}
	}
	return true
}

type npyDictParser struct {
	text string
	pos  int
}

func (p *npyDictParser) skipBlank() {
	for p.pos < len(p.text) {
		switch p.text[p.pos] {
		case ' ', '\t', '\r':
			p.pos++
		default:
			return
		}
	}
}

func (p *npyDictParser) expect(c byte) error {
	if p.pos >= len(p.text) || p.text[p.pos] != c {
		return fmt.Errorf("%w: malformed NPY header dictionary", errs.ErrInvalidSerialization)
	}
	p.pos++
	return nil
}

func (p *npyDictParser) consume(c byte) bool {
	if p.pos < len(p.text) && p.text[p.pos] == c {
		p.pos++
		return true
	}
	return false
}

func (p *npyDictParser) parseQuoted() (string, error) {
	if p.pos >= len(p.text) || (p.text[p.pos] != '\'' && p.text[p.pos] != '"') {
		return "", fmt.Errorf("%w: malformed NPY header string", errs.ErrInvalidSerialization)
	}
	quote := p.text[p.pos]
	p.pos++
	var b strings.Builder
	for p.pos < len(p.text) {
		c := p.text[p.pos]
		p.pos++
		switch c {
		case quote:
			return b.String(), nil
		case '\\':
			if p.pos >= len(p.text) {
				return "", fmt.Errorf("%w: malformed NPY header string escape", errs.ErrInvalidSerialization)
			}
			esc := p.text[p.pos]
			p.pos++
			if esc != '\'' && esc != '"' && esc != '\\' {
				return "", fmt.Errorf("%w: unsupported NPY header string escape", errs.ErrInvalidSerialization)
			}
			b.WriteByte(esc)
		default:
			b.WriteByte(c)
		}
	}
	return "", fmt.Errorf("%w: unterminated NPY header string", errs.ErrInvalidSerialization)
}

func (p *npyDictParser) parseBoolWord() (bool, error) {
	for _, word := range []string{"True", "False"} {
		if strings.HasPrefix(p.text[p.pos:], word) {
			end := p.pos + len(word)
			if end < len(p.text) {
				c := p.text[end]
				if c == '_' || ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9') {
					continue
				}
			}
			p.pos = end
			return word == "True", nil
		}
	}
	return false, fmt.Errorf("%w: malformed NPY fortran_order value", errs.ErrInvalidSerialization)
}

func (p *npyDictParser) parseShapeTuple() ([]int64, error) {
	if err := p.expect('('); err != nil {
		return nil, err
	}
	dims := make([]int64, 0)
	p.skipBlank()
	if p.consume(')') {
		return dims, nil
	}
	for {
		p.skipBlank()
		start := p.pos
		for p.pos < len(p.text) && p.text[p.pos] >= '0' && p.text[p.pos] <= '9' {
			p.pos++
		}
		if start == p.pos {
			return nil, fmt.Errorf("%w: malformed NPY shape dimension", errs.ErrInvalidSerialization)
		}
		dim, err := strconv.ParseInt(p.text[start:p.pos], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("%w: NPY shape dimension overflows int64", errs.ErrShapeOverflow)
		}
		dims = append(dims, dim)
		p.skipBlank()
		if p.consume(',') {
			p.skipBlank()
			if p.consume(')') {
				return dims, nil
			}
			continue
		}
		if p.consume(')') {
			return dims, nil
		}
		return nil, fmt.Errorf("%w: malformed NPY shape tuple", errs.ErrInvalidSerialization)
	}
}

// parseNPYDescr memetakan descriptor dtype NumPy subset terdokumentasi
// ke dtype GoTorch + byte order ter-resolve. Object/pickle dan semua
// kind di luar subset ditolak sebagai ErrUnsupportedOperation.
func parseNPYDescr(descr string) (dtype.DType, binary.ByteOrder, string, error) {
	unsupported := func() (dtype.DType, binary.ByteOrder, string, error) {
		return dtype.Invalid, nil, "", fmt.Errorf("%w: NPY dtype descriptor %q is outside the supported subset", errs.ErrUnsupportedOperation, descr)
	}
	if len(descr) < 2 || len(descr) > 4 {
		return unsupported()
	}
	orderName := "little"
	order := binary.ByteOrder(binary.LittleEndian)
	rest := descr
	switch rest[0] {
	case '<':
		rest = rest[1:]
	case '>':
		orderName = "big"
		order = binary.BigEndian
		rest = rest[1:]
	case '|', '=':
		rest = rest[1:]
	}
	if len(rest) < 2 {
		return unsupported()
	}
	kind := rest[0]
	sizeText := rest[1:]
	for i := 0; i < len(sizeText); i++ {
		if sizeText[i] < '0' || sizeText[i] > '9' {
			return unsupported()
		}
	}
	size, err := strconv.Atoi(sizeText)
	if err != nil {
		return unsupported()
	}
	var target dtype.DType
	switch kind {
	case 'b':
		if size != 1 {
			return unsupported()
		}
		target = dtype.Bool
	case 'i':
		switch size {
		case 1:
			target = dtype.Int8
		case 2:
			target = dtype.Int16
		case 4:
			target = dtype.Int32
		case 8:
			target = dtype.Int64
		default:
			return unsupported()
		}
	case 'l':
		switch size {
		case 4:
			target = dtype.Int32
		case 8:
			target = dtype.Int64
		default:
			return unsupported()
		}
	case 'q':
		if size != 8 {
			return unsupported()
		}
		target = dtype.Int64
	case 'u':
		switch size {
		case 1:
			target = dtype.Uint8
		case 2:
			target = dtype.Uint16
		case 4:
			target = dtype.Uint32
		case 8:
			target = dtype.Uint64
		default:
			return unsupported()
		}
	case 'L':
		switch size {
		case 4:
			target = dtype.Uint32
		case 8:
			target = dtype.Uint64
		default:
			return unsupported()
		}
	case 'Q':
		if size != 8 {
			return unsupported()
		}
		target = dtype.Uint64
	case 'f':
		switch size {
		case 2:
			target = dtype.Float16
		case 4:
			target = dtype.Float32
		case 8:
			target = dtype.Float64
		default:
			return unsupported()
		}
	case 'c':
		switch size {
		case 8:
			target = dtype.Complex64
		case 16:
			target = dtype.Complex128
		default:
			return unsupported()
		}
	default:
		// Termasuk 'O' (object/pickle), 'V' (void/structured),
		// 'S'/'U' (string), 'M'/'m' (datetime): semua di luar subset.
		return unsupported()
	}
	if descr[0] == '|' {
		elemSize, err := target.Size()
		if err != nil || elemSize != 1 {
			return dtype.Invalid, nil, "", fmt.Errorf("%w: NPY dtype descriptor %q uses not-applicable byte order for multi-byte elements", errs.ErrInvalidSerialization, descr)
		}
		orderName = "little"
		order = binary.LittleEndian
	}
	return target, order, orderName, nil
}
