package nncompile

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// LowerInputs memvalidasi kontrak dan seluruh himpunan parameter
// terlebih dahulu, dan hanya kemudian membuat nilai graph pada builder.
// Kegagalan validasi tidak menambahkan nilai apa pun ke builder dan
// mengembalikan IO nil, sehingga tidak ada executable parsial yang
// pernah diterbitkan dari panggilan yang gagal ini. Parameter wajib
// ber-mode seeded (ParameterInput): kontrak ini menolak mode konstanta
// untuk model penuh karena snapshot konstanta mengembungkan graph
// (lihat audit T33.0). Token ID masuk sebagai IndexInput int64.
func (c DecoderLoweringContract) LowerInputs(b *Builder, params map[string]*nn.Parameter) (*DecoderGraphInputs, error) {
	if b == nil {
		return nil, fmt.Errorf("%w: nil nncompile builder", errs.ErrInvalidArgument)
	}
	if b.err != nil {
		return nil, b.err
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	if params == nil {
		return nil, fmt.Errorf("%w: decoder parameters are required", errs.ErrInvalidArgument)
	}
	expectedShapes, err := c.ExpectedParameterShapes()
	if err != nil {
		return nil, err
	}
	expectedNames := make([]string, 0, len(expectedShapes))
	for name := range expectedShapes {
		expectedNames = append(expectedNames, name)
	}
	sort.Strings(expectedNames)
	for _, name := range expectedNames {
		param, ok := params[name]
		if !ok {
			return nil, fmt.Errorf("%w: missing decoder parameter %q", errs.ErrInvalidArgument, name)
		}
		if param == nil {
			return nil, fmt.Errorf("%w: decoder parameter %q is nil", errs.ErrInvalidArgument, name)
		}
		value := param.Value()
		if value == nil {
			return nil, fmt.Errorf("%w: decoder parameter %q is closed", errs.ErrInvalidState, name)
		}
		meta, err := value.Metadata()
		if err != nil {
			return nil, err
		}
		if meta.DType() != c.Specialization.DType {
			return nil, fmt.Errorf("%w: decoder parameter %q dtype %s, want %s", errs.ErrUnsupportedDType, name, meta.DType(), c.Specialization.DType)
		}
		if !equalInt64Slices(meta.Shape().Dims(), expectedShapes[name]) {
			return nil, fmt.Errorf("%w: decoder parameter %q shape %v, want %v", errs.ErrInvalidShape, name, meta.Shape().Dims(), expectedShapes[name])
		}
	}
	providedNames := make([]string, 0, len(params))
	for name := range params {
		providedNames = append(providedNames, name)
	}
	sort.Strings(providedNames)
	for _, name := range providedNames {
		if _, ok := expectedShapes[name]; !ok {
			return nil, fmt.Errorf("%w: unexpected decoder parameter %q", errs.ErrInvalidArgument, name)
		}
	}

	arch := c.Architecture
	spec := c.Specialization
	inputs := &DecoderGraphInputs{Parameters: make(map[string]*compiler.Value, len(expectedNames))}
	inputs.Tokens = b.IndexInput([]int64{spec.Batch, spec.SeqLen})
	if inputs.Tokens == nil {
		return nil, b.err
	}
	pairs := arch.HeadDim / 2
	inputs.RopeCosine = b.Input(spec.DType, []int64{spec.SeqLen, pairs})
	if inputs.RopeCosine == nil {
		return nil, b.err
	}
	inputs.RopeSine = b.Input(spec.DType, []int64{spec.SeqLen, pairs})
	if inputs.RopeSine == nil {
		return nil, b.err
	}
	if spec.HasPaddingMask {
		inputs.PaddingMask = b.Input(spec.DType, []int64{spec.Batch, 1, spec.SeqLen, spec.KVLength})
		if inputs.PaddingMask == nil {
			return nil, b.err
		}
	}
	if spec.KVCapacity > 0 {
		// Jalur terbucket (ADR-0022): masker atensi lengkap menjadi input
		// pemanggilan berbentuk [batch, 1, seq, GraphKeyLength]; tidak ada
		// masker kausal bake-in pada jalur ini.
		inputs.AttentionMask = b.Input(spec.DType, []int64{spec.Batch, 1, spec.SeqLen, spec.GraphKeyLength()})
		if inputs.AttentionMask == nil {
			return nil, b.err
		}
	}
	if spec.IsDecode() {
		inputs.KVKeys = make([]*compiler.Value, 0, arch.Layers)
		inputs.KVValues = make([]*compiler.Value, 0, arch.Layers)
		// Input KV membawa kunci/nilai tercache: tepat KVLength-SeqLen pada
		// jalur exact, atau KVCapacity terpadu (kunci valid left-aligned)
		// pada jalur terbucket. Proyeksi token baru digabung di belakangnya
		// di dalam graph pada lowering T33.3; panjang total graph adalah
		// GraphKeyLength (sama dengan KVLength hanya pada jalur exact).
		cachedLength := spec.CachedLength()
		for layer := int64(0); layer < arch.Layers; layer++ {
			kvShape := []int64{spec.Batch, arch.KVHeads, cachedLength, arch.HeadDim}
			key := b.Input(spec.DType, kvShape)
			if key == nil {
				return nil, b.err
			}
			value := b.Input(spec.DType, kvShape)
			if value == nil {
				return nil, b.err
			}
			inputs.KVKeys = append(inputs.KVKeys, key)
			inputs.KVValues = append(inputs.KVValues, value)
		}
	}
	for _, name := range expectedNames {
		value := b.ParameterInput(spec.DType, expectedShapes[name])
		if value == nil {
			return nil, b.err
		}
		inputs.Parameters[name] = value
		// Daftarkan sebagai seeded agar lowering komponen (Linear/
		// Norm lewat ConstantParameter) memakai value ini, bukan
		// snapshot konstanta — kontrak T33.1 melarang konstanta untuk
		// model penuh dan graph sesi dipakai ulang antar langkah.
		b.registerSeededParameter(params[name], value)
	}
	if b.err != nil {
		return nil, b.err
	}
	return inputs, nil
}

func equalInt64Slices(a []int64, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
