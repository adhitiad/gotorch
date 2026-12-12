package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Parser struktur modul MLIR subset: satu module berisi func.func.
// Badan fungsi disimpan sebagai irisan token; parsing op per-op
// terjadi saat konversi berjalan (hanya fungsi yang benar-benar
// tercapai dari entry yang diurai penuh).

type shArg struct {
	name string
	typ  shType
}

type shFunc struct {
	name    string
	public  bool
	args    []shArg
	results []shType
	body    []shTok
}

func parseShModule(toks []shTok, limits ONNXLimits) (map[string]*shFunc, []string, error) {
	c := &shCursor{toks: toks}
	if err := c.expectWord("module"); err != nil {
		return nil, nil, err
	}
	if c.peek().kind == shTokFunc {
		c.next()
	}
	if c.acceptWord("attributes") {
		if err := c.skipGroup("{", "}"); err != nil {
			return nil, nil, err
		}
	}
	if err := c.expectPunct("{"); err != nil {
		return nil, nil, err
	}
	funcs := make(map[string]*shFunc)
	var order []string
	for {
		if c.acceptPunct("}") {
			break
		}
		tok := c.peek()
		if tok.kind == shEOF {
			return nil, nil, shInvalid(tok, "unterminated module")
		}
		if !tok.isWord("func.func") {
			return nil, nil, fmt.Errorf("%w: StableHLO line %d: top-level op %s is outside the func-only subset", errs.ErrUnsupportedOperation, tok.line, tok.describe())
		}
		f, err := parseShFunc(c, limits)
		if err != nil {
			return nil, nil, err
		}
		if _, dup := funcs[f.name]; dup {
			return nil, nil, fmt.Errorf("%w: StableHLO duplicate function %q", errs.ErrInvalidSerialization, f.name)
		}
		funcs[f.name] = f
		order = append(order, f.name)
		if len(order) > limits.MaxNodes {
			return nil, nil, resourceCountLimit("stablehlo_functions", len(order), limits.MaxNodes)
		}
	}
	if c.peek().kind != shEOF {
		return nil, nil, shInvalid(c.peek(), "trailing tokens after module")
	}
	if len(funcs) == 0 {
		return nil, nil, fmt.Errorf("%w: StableHLO module has no functions", errs.ErrInvalidSerialization)
	}
	return funcs, order, nil
}

func parseShFunc(c *shCursor, limits ONNXLimits) (*shFunc, error) {
	if err := c.expectWord("func.func"); err != nil {
		return nil, err
	}
	f := &shFunc{public: true}
	if c.acceptWord("private") {
		f.public = false
	} else {
		c.acceptWord("public")
	}
	nameTok := c.next()
	if nameTok.kind != shTokFunc {
		return nil, shInvalid(nameTok, "expected function name, got %s", nameTok.describe())
	}
	f.name = nameTok.text
	if err := c.expectPunct("("); err != nil {
		return nil, err
	}
	for {
		if c.acceptPunct(")") {
			break
		}
		argTok := c.next()
		if argTok.kind != shValue {
			return nil, shInvalid(argTok, "expected function argument value, got %s", argTok.describe())
		}
		if err := c.expectPunct(":"); err != nil {
			return nil, err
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
		f.args = append(f.args, shArg{name: argTok.text, typ: typ})
		if len(f.args) > limits.MaxInputs {
			return nil, resourceCountLimit("stablehlo_func_args", len(f.args), limits.MaxInputs)
		}
		if c.acceptPunct(",") {
			continue
		}
		if err := c.expectPunct(")"); err != nil {
			return nil, err
		}
		break
	}
	if c.peek().kind == shArrow {
		c.next()
		results, err := parseShTypeList(c)
		if err != nil {
			return nil, err
		}
		f.results = results
	}
	// Atribut fungsi sesudah signature: grup '{' yang isinya dimulai
	// pola word '=' dibedakan dari badan (yang dimulai nilai SSA atau
	// terminator) — heuristik yang cukup untuk keluaran printer JAX.
	for c.peek().isPunct("{") && c.peekAt(1).kind == shWord && c.peekAt(2).isPunct("=") {
		if err := c.skipGroup("{", "}"); err != nil {
			return nil, err
		}
	}
	body, err := c.collectGroup("{", "}")
	if err != nil {
		return nil, err
	}
	f.body = body
	return f, nil
}
