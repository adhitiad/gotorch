package transformer

import (
	"testing"
)

// TestDecoderOnlyPaddingMaskMatchesSingleSequences memverifikasi semantik
// padding/masking model-level (T30.3): forward batched dengan padding kanan
// menghasilkan logits yang sama per posisi nyata dengan forward
// single-sequence tanpa padding. Jalur serving tidak memakai batched
// padded forward; test ini mengunci kontrak mask untuk jalur referensi.
func TestDecoderOnlyPaddingMaskMatchesSingleSequences(t *testing.T) {
	desc, cfg := decoderOnlyTestConfig(true)
	model, err := NewDecoderOnlyModel("pad", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()

	vocab := 11
	tape, ctx := newTestTape(t)
	defer tape.Close()
	batchTokens := newVariable(t, tape, newIntTensor(t, []int64{2, 4}, []int64{1, 2, 3, 4, 5, 6, 0, 0}), false)
	// paddingMask [batch*keyLen]: 1 = token aktif, 0 = padding.
	mask := []int64{1, 1, 1, 1, 1, 1, 0, 0}
	out, err := model.Forward(ctx, batchTokens, mask)
	if err != nil {
		t.Fatalf("batched Forward: %v", err)
	}
	batched := variableValues(t, out)
	if len(batched) != 2*4*vocab {
		t.Fatalf("batched logits length %d, want %d", len(batched), 2*4*vocab)
	}

	single0 := runDecoderOnly(t, model, []int64{1, 2, 3, 4}, 1, 4)
	single1 := runDecoderOnly(t, model, []int64{5, 6}, 1, 2)

	row0 := batched[:4*vocab]
	assertFloatClose(t, "row0 padded vs single", row0, single0, 1e-5)

	row1Real := batched[4*vocab : 4*vocab+2*vocab]
	assertFloatClose(t, "row1 real positions padded vs single", row1Real, single1, 1e-5)
}
