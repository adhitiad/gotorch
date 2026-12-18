package transformer

import (
	"math/rand"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// kvStepValues menjalankan satu langkah ForwardWithKV tanpa *testing.T agar
// aman dipakai dari goroutine; mengembalikan nilai output sebagai float64.
func kvStepValues(model *DecoderOnlyModel, state *KVState, tokens []int64) ([]float64, error) {
	tape, err := nn.NewTape()
	if err != nil {
		return nil, err
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		return nil, err
	}
	tok, err := tensor.From(tokens, 1, int64(len(tokens)))
	if err != nil {
		return nil, err
	}
	v, err := tape.NewVariable(tok, false)
	if err != nil {
		return nil, err
	}
	res, err := model.ForwardWithKV(ctx, v, state)
	if err != nil {
		return nil, err
	}
	value, err := res.Value()
	if err != nil {
		return nil, err
	}
	defer value.Close()
	vals, err := tensor.Read[float32](value)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(vals))
	for i, x := range vals {
		out[i] = float64(x)
	}
	return out, nil
}

// TestKVVariableSequenceLengthsParity mencakup panjang prompt variabel:
// prefill+decode (dengan split berbeda) harus sama dengan full forward.
func TestKVVariableSequenceLengthsParity(t *testing.T) {
	model := newKVTestModel(t, "")
	for total := int64(1); total <= 6; total++ {
		tokens := make([]int64, total)
		for i := range tokens {
			tokens[i] = int64((i * 3) % 11)
		}
		full := runDecoderOnly(t, model, tokens, 1, total)
		for _, split := range []int64{1, total / 2, total} {
			if split < 1 || split > total {
				continue
			}
			state, err := NewKVState(2)
			if err != nil {
				t.Fatal(err)
			}
			var got []float64
			out, err := kvStepValues(model, state, tokens[:split])
			if err != nil {
				t.Fatalf("total=%d split=%d: %v", total, split, err)
			}
			got = append(got, out...)
			if split < total {
				out, err = kvStepValues(model, state, tokens[split:])
				if err != nil {
					t.Fatalf("total=%d split=%d decode: %v", total, split, err)
				}
				got = append(got, out...)
			}
			assertFloatClose(t, "variable length", got, full, 1e-5)
			if err := state.Close(); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// TestKVCacheGrowthParity mencakup pertumbuhan cache token-per-token sampai
// belasan langkah: panjang state bertambah tepat satu dan hasil akhir sama
// dengan full forward.
func TestKVCacheGrowthParity(t *testing.T) {
	model := newKVTestModel(t, "")
	const total = 12
	tokens := make([]int64, total)
	for i := range tokens {
		tokens[i] = int64(i % 11)
	}
	full := runDecoderOnly(t, model, tokens, 1, total)
	state, err := NewKVState(2)
	if err != nil {
		t.Fatal(err)
	}
	defer state.Close()
	var got []float64
	for i := int64(0); i < total; i++ {
		out, err := kvStepValues(model, state, tokens[i:i+1])
		if err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
		got = append(got, out...)
		if state.Len() != i+1 {
			t.Fatalf("step %d: state.Len() = %d, want %d", i, state.Len(), i+1)
		}
	}
	assertFloatClose(t, "cache growth", got, full, 1e-5)
}

// TestKVConcurrentSessionsParity mencakup banyak sesi KV bersamaan pada model
// yang sama: tiap stream punya state sendiri dan hasilnya sama dengan full
// forward masing-masing. Jalankan dengan -race untuk memeriksa data race.
func TestKVConcurrentSessionsParity(t *testing.T) {
	model := newKVTestModel(t, "")
	streams := [][]int64{
		{1, 2, 3, 4, 5},
		{5, 4, 3},
		{0, 7},
	}
	want := make([][]float64, len(streams))
	for i, tokens := range streams {
		want[i] = runDecoderOnly(t, model, tokens, 1, int64(len(tokens)))
	}
	got := make([][]float64, len(streams))
	errs := make([]error, len(streams))
	var wg sync.WaitGroup
	for i, tokens := range streams {
		i, tokens := i, tokens
		wg.Add(1)
		go func() {
			defer wg.Done()
			state, err := NewKVState(2)
			if err != nil {
				errs[i] = err
				return
			}
			defer state.Close()
			got[i], errs[i] = kvStepValues(model, state, tokens)
		}()
	}
	wg.Wait()
	for i := range streams {
		if errs[i] != nil {
			t.Fatalf("stream %d: %v", i, errs[i])
		}
		assertFloatClose(t, "concurrent sessions", got[i], want[i], 1e-5)
	}
}

// TestKVMHAHeadsParity mencakup MHA (KeyValueHeads == QueryHeads) selain GQA
// yang sudah menjadi default tes.
func TestKVMHAHeadsParity(t *testing.T) {
	desc, cfg := decoderOnlyTestConfig(true)
	cfg.KeyValueHeads = cfg.QueryHeads // MHA
	cfg.RNG = rand.New(rand.NewSource(11))
	model, err := NewDecoderOnlyModel("kv-mha", desc, cfg)
	if err != nil {
		t.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	tokens := []int64{1, 2, 3, 4}
	full := runDecoderOnly(t, model, tokens, 1, int64(len(tokens)))
	state, err := NewKVState(int(cfg.Layers))
	if err != nil {
		t.Fatal(err)
	}
	defer state.Close()
	got, err := kvStepValues(model, state, tokens)
	if err != nil {
		t.Fatal(err)
	}
	assertFloatClose(t, "MHA heads", got, full, 1e-5)
}

var _ = dtype.Float32
