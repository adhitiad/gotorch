package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// T42.3: batas ekspor/impor graf JAX/Flax melalui teks StableHLO
// (jalur `jax.jit(fn).lower(...).as_text("stablehlo")` dari JAX 0.12).
// Teks MLIR adalah bentuk serialisasi StableHLO kanonik yang dapat
// didiff; jalur biner `jax.export.serialize()` tidak dipakai karena
// membutuhkan paket flatbuffers di venv tooling tanpa manfaat subset
// tambahan. Hasil konversi adalah ONNXModel kanonik yang dieksekusi
// ONNXExecutor (dan dapat direndahkan T42.4 bila statis) — tidak ada
// executor JAX kedua dan tidak ada dependensi JAX/Python di core.
// MLX dinyatakan NO-GO pada host ini (tidak ada runtime yang loadable
// di Windows x86_64); lihat audit T42.3.

// ParseStableHLO mengurai teks modul StableHLO dan mengonversikannya
// ke model ONNX pada subset T42.3. entryName kosong memilih fungsi
// publik "main", lalu fungsi publik pertama dalam urutan modul.
// Kepemilikan: data borrowed selama panggilan; model hasil owned
// pemanggil (wajib Close).
func ParseStableHLO(data []byte, limits ONNXLimits, entryName string) (*ONNXModel, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if int64(len(data)) > limits.MaxFileBytes {
		return nil, &ResourceLimitError{Limit: "stablehlo_file_bytes", Actual: int64(len(data)), Allowed: limits.MaxFileBytes}
	}
	toks, err := lexStableHLO(data, limits)
	if err != nil {
		return nil, err
	}
	funcs, order, err := parseShModule(toks, limits)
	if err != nil {
		return nil, err
	}
	entry, err := selectShEntry(funcs, order, entryName)
	if err != nil {
		return nil, err
	}
	return convertStableHLOGraph(entry, funcs, limits)
}

// ImportStableHLOFile membaca satu berkas teks StableHLO dari disk
// dengan batas limits yang sama. Model hasil owned pemanggil.
func ImportStableHLOFile(path string, limits ONNXLimits, entryName string) (*ONNXModel, error) {
	data, err := readTFBoundedFile(path, limits)
	if err != nil {
		return nil, err
	}
	return ParseStableHLO(data, limits, entryName)
}

func selectShEntry(funcs map[string]*shFunc, order []string, entryName string) (*shFunc, error) {
	name := strings.TrimPrefix(entryName, "@")
	if name != "" {
		f, ok := funcs[name]
		if !ok {
			return nil, fmt.Errorf("%w: StableHLO entry function %q not found", errs.ErrInvalidArgument, entryName)
		}
		return f, nil
	}
	if f, ok := funcs["main"]; ok && f.public {
		return f, nil
	}
	for _, name := range order {
		if funcs[name].public {
			return funcs[name], nil
		}
	}
	return nil, fmt.Errorf("%w: StableHLO module has no public entry function", errs.ErrInvalidArgument)
}

func convertStableHLOGraph(entry *shFunc, funcs map[string]*shFunc, limits ONNXLimits) (*ONNXModel, error) {
	model, err := convertStableHLOInternal(entry, funcs, limits)
	if err != nil {
		if model != nil {
			_ = model.Close()
		}
		return nil, err
	}
	return model, nil
}

func convertStableHLOInternal(entry *shFunc, funcs map[string]*shFunc, limits ONNXLimits) (*ONNXModel, error) {
	model, err := NewONNXModel(8, 13, "stablehlo-graph")
	if err != nil {
		return nil, err
	}
	if err := model.SetLimits(limits); err != nil {
		_ = model.Close()
		return nil, err
	}
	conv := &shConverter{
		limits:     limits,
		model:      model,
		funcs:      funcs,
		shapes:     make(map[string][]int64),
		dtypes:     make(map[string]dtype.DType),
		consts:     make(map[string]*tensor.Tensor),
		scalarVal:  make(map[string]float64),
		valueAlias: make(map[string]string),
	}
	defer conv.closeOwned()
	scope := &shScope{fn: entry}
	for _, arg := range entry.args {
		if arg.typ.Dynamic {
			return model, fmt.Errorf("%w: StableHLO entry argument %q has a dynamic shape; the subset requires static shapes", errs.ErrUnsupportedOperation, arg.name)
		}
		dt, err := arg.typ.dtype()
		if err != nil {
			return model, err
		}
		name := conv.valName(scope, arg.name)
		info := ONNXValueInfo{Name: name, DType: dt, Shape: append([]int64(nil), arg.typ.Dims...), ShapeKnown: true}
		if err := model.AddInput(info); err != nil {
			return model, err
		}
		if err := conv.recordType(name, arg.typ); err != nil {
			return model, err
		}
	}
	outputs, err := conv.convertBody(scope, 0)
	if err != nil {
		return model, err
	}
	seenOutputs := make(map[string]bool)
	for _, outName := range outputs {
		if seenOutputs[outName] {
			return model, fmt.Errorf("%w: StableHLO entry returns value %q twice", errs.ErrInvalidArgument, outName)
		}
		seenOutputs[outName] = true
		if len(model.Outputs) >= limits.MaxOutputs {
			return model, resourceCountLimit("stablehlo_outputs", len(model.Outputs)+1, limits.MaxOutputs)
		}
		dt := conv.dtypes[outName]
		if dt == dtype.Invalid {
			dt = dtype.Float32
		}
		info := ONNXValueInfo{Name: outName, DType: dt, ShapeKnown: false}
		if dims, known := conv.shapes[outName]; known {
			info.Shape = append([]int64(nil), dims...)
			info.ShapeKnown = true
		}
		// Append manual: AddOutput menolak nama yang sudah terdaftar di
		// types (recordType mendaftarkan nilai antara sejak emisi),
		// padahal registrasi itulah yang membuat validasi node benar.
		model.Outputs = append(model.Outputs, info)
	}
	for name, dims := range conv.shapes {
		if dims == nil {
			continue
		}
		model.shapes[name] = append([]int64(nil), dims...)
		if dt := conv.dtypes[name]; dt != dtype.Invalid {
			model.types[name] = dt
		}
	}
	if err := validateONNXModel(model); err != nil {
		return model, fmt.Errorf("converted StableHLO graph: %w", err)
	}
	return model, nil
}

type shConverter struct {
	limits     ONNXLimits
	model      *ONNXModel
	funcs      map[string]*shFunc
	shapes     map[string][]int64
	dtypes     map[string]dtype.DType
	consts     map[string]*tensor.Tensor
	constOwned []*tensor.Tensor
	scalarVal  map[string]float64
	valueAlias map[string]string
	counter    int
	callCount  int
}

type shScope struct {
	fn     *shFunc
	alias  map[string]string
	suffix string
}

func (c *shConverter) closeOwned() {
	for _, t := range c.constOwned {
		_ = t.Close()
	}
	c.constOwned = nil
}

func parseShValueOperands(c *shCursor) ([]string, error) {
	var out []string
	for c.peek().kind == shValue {
		out = append(out, c.next().text)
		if !c.acceptPunct(",") {
			break
		}
	}
	return out, nil
}

func parseShIntList(c *shCursor) ([]int64, error) {
	if err := c.expectPunct("["); err != nil {
		return nil, err
	}
	var out []int64
	for {
		if c.acceptPunct("]") {
			return out, nil
		}
		tok := c.next()
		if tok.kind != shNumber {
			return nil, shInvalid(tok, "expected integer in list, got %s", tok.describe())
		}
		v, err := parseShInt(tok.text)
		if err != nil {
			return nil, shInvalid(tok, "malformed integer %q", tok.text)
		}
		out = append(out, v)
		c.acceptPunct(",")
	}
}

// convertBody mengonversi satu badan fungsi. Mengembalikan nama ONNX
// nilai-nilai return dalam urutan kemunculannya.
func (c *shConverter) convertBody(scope *shScope, depth int) ([]string, error) {
	if depth > c.limits.MaxDepth {
		return nil, &ResourceLimitError{Limit: "stablehlo_call_depth", Actual: int64(depth), Allowed: int64(c.limits.MaxDepth)}
	}
	cur := &shCursor{toks: scope.fn.body}
	for {
		tok := cur.peek()
		if tok.kind == shEOF {
			return nil, fmt.Errorf("%w: StableHLO function %q has no return", errs.ErrInvalidSerialization, scope.fn.name)
		}
		if tok.isWord("return") {
			cur.next()
			operands, err := parseShValueOperands(cur)
			if err != nil {
				return nil, err
			}
			if _, _, err := parseShTypeSig(cur); err != nil {
				return nil, err
			}
			out := make([]string, len(operands))
			for i, op := range operands {
				out[i] = c.valName(scope, op)
			}
			return out, nil
		}
		if tok.kind != shValue {
			return nil, shInvalid(tok, "unexpected token %s in function %q body", tok.describe(), scope.fn.name)
		}
		resultSSA := cur.next().text
		if err := cur.expectPunct("="); err != nil {
			return nil, err
		}
		opTok := cur.next()
		var opName string
		switch opTok.kind {
		case shWord, shString:
			opName = opTok.text
		default:
			return nil, shInvalid(opTok, "expected operation name, got %s", opTok.describe())
		}
		if err := c.convertOp(cur, scope, resultSSA, opName, depth); err != nil {
			return nil, fmt.Errorf("StableHLO function %q op %q: %w", scope.fn.name, opName, err)
		}
	}
}

func (c *shConverter) convertCall(cur *shCursor, scope *shScope, resultSSA string, depth int) error {
	nameTok := cur.next()
	if nameTok.kind != shTokFunc {
		return shInvalid(nameTok, "expected callee name, got %s", nameTok.describe())
	}
	callee, ok := c.funcs[nameTok.text]
	if !ok {
		return fmt.Errorf("%w: StableHLO call to unknown function %q", errs.ErrInvalidArgument, nameTok.text)
	}
	if err := cur.expectPunct("("); err != nil {
		return err
	}
	operands, err := parseShValueOperands(cur)
	if err != nil {
		return err
	}
	if err := cur.expectPunct(")"); err != nil {
		return err
	}
	_, outType, err := parseShTypeSig(cur)
	if err != nil {
		return err
	}
	if len(operands) != len(callee.args) {
		return fmt.Errorf("%w: StableHLO call @%s has %d operands for %d parameters", errs.ErrInvalidArgument, callee.name, len(operands), len(callee.args))
	}
	c.callCount++
	suffix := fmt.Sprintf("inl%d", c.callCount)
	alias := make(map[string]string, len(callee.args))
	for i, arg := range callee.args {
		alias[arg.name] = c.valName(scope, operands[i])
	}
	returns, err := c.convertBody(&shScope{fn: callee, alias: alias, suffix: suffix}, depth+1)
	if err != nil {
		return err
	}
	if len(returns) != 1 {
		return fmt.Errorf("%w: StableHLO call @%s returns %d values; the subset supports single-result calls", errs.ErrUnsupportedOperation, callee.name, len(returns))
	}
	resultName := c.valName(scope, resultSSA)
	c.valueAlias[resultName] = returns[0]
	return c.recordType(resultName, outType)
}
