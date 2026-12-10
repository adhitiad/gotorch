package transformer

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// ForwardWithKV menjalankan forward decoder-only inkremental satu langkah
// (T30.1): hanya token pada tokens yang diproses; state menyimpan key/value
// semua layer untuk token-token sebelumnya. Panggilan pertama dengan state
// kosong adalah prefill (posisi absolut mulai 0); panggilan berikut memakai
// offset posisi sebesar Len(state) sebelum panggilan. Padding mask tidak
// didukung pada jalur ini (batch efektif satu stream tanpa padding).
//
// State hanya berubah bila seluruh langkah berhasil; pada error state
// tidak berubah dan pemanggil boleh mencoba lagi atau menutup stream.
// State tidak aman untuk pemakaian bersamaan antar goroutine.
func (m *DecoderOnlyModel) ForwardWithKV(ctx *nn.Context, tokens *autograd.Variable, state *KVState) (*autograd.Variable, error) {
	if m == nil || m.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := state.checkUsable(); err != nil {
		return nil, err
	}
	if state.Layers() != len(m.Blocks) {
		return nil, fmt.Errorf("%w: KV state has %d layers, model has %d layers", errs.ErrInvalidArgument, state.Layers(), len(m.Blocks))
	}
	tokenValue, err := tokens.Value()
	if err != nil {
		return nil, err
	}
	tokenDims, _, err := tensorDims(tokenValue)
	_ = tokenValue.Close()
	if err != nil {
		return nil, err
	}
	if len(tokenDims) != 2 || tokenDims[0] <= 0 || tokenDims[1] <= 0 {
		return nil, fmt.Errorf("%w: KV forward tokens shape %v, want [batch, time] positive", errs.ErrInvalidShape, tokenDims)
	}
	startPos := state.Len()
	if startPos > 0 {
		for i, entry := range state.layers {
			if entry.empty() {
				return nil, fmt.Errorf("%w: KV state layer %d is empty at cached length %d", errs.ErrInvalidState, i, startPos)
			}
		}
	}
	x, err := m.Embedding.Forward(ctx, tokens)
	if err != nil {
		return nil, err
	}
	if m.Position != nil {
		x, err = m.Position.forwardWithOffset(ctx, x, startPos)
		if err != nil {
			return nil, err
		}
	}
	nexts := make([]*LayerKVState, len(m.Blocks))
	for i, block := range m.Blocks {
		prev := state.layers[i]
		if prev == nil {
			// Entri kosong berstate (bukan nil): nil pada block berarti
			// jalur legacy tanpa pencatatan cache.
			prev = &LayerKVState{}
		}
		out, next, err := block.forwardWithKV(ctx, x, nil, prev, startPos)
		if next != nil {
			nexts[i] = next
		}
		if err != nil {
			closeLayerStates(nexts)
			return nil, err
		}
		x = out
	}
	x, err = m.FinalNorm.Forward(ctx, x)
	if err != nil {
		closeLayerStates(nexts)
		return nil, err
	}
	if m.Head != nil {
		x, err = m.Head.Forward(ctx, x)
		if err != nil {
			closeLayerStates(nexts)
			return nil, err
		}
	}
	state.commit(nexts, startPos+tokenDims[1])
	return x, nil
}
