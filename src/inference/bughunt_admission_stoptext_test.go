package inference

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi D3-1: MaxActiveRequests/MaxActiveTokens harus ditegakkan
// di admission (sebelumnya cabang MaxActiveRequests adalah subset
// dead code dari queue-full, dan MaxActiveTokens tidak pernah
// dibandingkan terhadap apa pun).
func TestRequestSchedulerActiveLimitsEnforced(t *testing.T) {
	newBlockingScheduler := func(t *testing.T, adm AdmissionConfig) (*RequestScheduler, chan struct{}, *atomic.Int32) {
		t.Helper()
		block := make(chan struct{})
		started := &atomic.Int32{}
		s, err := NewRequestSchedulerWithAdmission(SchedulerConfig{Workers: 4, QueueSize: 16}, adm, func(ctx context.Context, in any) (any, error) {
			started.Add(1)
			select {
			case <-block:
				return in, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Start(context.Background()); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { close(block); _ = s.Close() })
		return s, block, started
	}
	waitStarted := func(t *testing.T, started *atomic.Int32, want int32) {
		t.Helper()
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			if started.Load() >= want {
				return
			}
			time.Sleep(2 * time.Millisecond)
		}
		t.Fatalf("infer started %d times, want >= %d", started.Load(), want)
	}

	t.Run("max active requests", func(t *testing.T) {
		s, _, started := newBlockingScheduler(t, AdmissionConfig{MaxQueue: 10, MaxActiveRequests: 1})
		if _, err := s.Submit(context.Background(), 1); err != nil {
			t.Fatal(err)
		}
		waitStarted(t, started, 1)
		if _, err := s.Submit(context.Background(), 2); !errors.Is(err, errs.ErrResourceExhausted) {
			t.Fatalf("second Submit err = %v, want ErrResourceExhausted (active limit 1)", err)
		}
	})

	t.Run("max active tokens", func(t *testing.T) {
		s, _, started := newBlockingScheduler(t, AdmissionConfig{MaxQueue: 10, MaxActiveTokens: 10})
		cost := CostEstimate{PromptTokens: 5, MaxNewTokens: 5, TotalTokens: 10}
		if _, err := s.SubmitRequest(context.Background(), 1, RequestMeta{Cost: cost}); err != nil {
			t.Fatal(err)
		}
		waitStarted(t, started, 1)
		if _, err := s.SubmitRequest(context.Background(), 2, RequestMeta{Cost: cost}); !errors.Is(err, errs.ErrResourceExhausted) {
			t.Fatalf("second SubmitRequest err = %v, want ErrResourceExhausted (active token limit 10)", err)
		}
	})
}

// Regresi D3-4: stop string multi-token harus memicu ketika teks
// terakumulasi mencapai akhiran stop string.
func TestStopStringsMultiTokenMatch(t *testing.T) {
	g := &TextGenerator{StopStrings: []string{"ab"}}
	cond := g.stopCondition(10)
	if cond(10, "a", []int64{10}) {
		t.Fatal("stop condition matched after first token 'a', want continue")
	}
	if !cond(11, "b", []int64{10, 11}) {
		t.Fatal("stop condition did not match accumulated 'ab'")
	}

	gg := &GGUFGenerator{stopStrings: []string{"END"}}
	cond2 := gg.buildStopCondition(10)
	if cond2(1, "EN", []int64{1}) {
		t.Fatal("gguf stop condition matched after 'EN', want continue")
	}
	if !cond2(2, "D", []int64{1, 2}) {
		t.Fatal("gguf stop condition did not match accumulated 'END'")
	}
}

// Regresi D3-5: Text adalah teks hasil Decode (special token
// dilewati), bukan concatenasi mentah Token() yang menyertakan
// "<eos>".
func TestTextGeneratorTextDecodesSpecialTokens(t *testing.T) {
	seq := []int64{105, 1} // 'b', EOS pada ByteTokenizer
	idx := 0
	forward := func(_ context.Context, _ []int64, _ *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		vocab := int64(263)
		logits := make([]float32, vocab)
		next := seq[len(seq)-1]
		if idx < len(seq) {
			next = seq[idx]
		}
		idx++
		logits[next] = 10
		tensorOut, err := tensor.NewTensor(dtype.Float32, 1, 1, vocab)
		if err != nil {
			return nil, nil, err
		}
		if err := tensor.Write(tensorOut, logits); err != nil {
			_ = tensorOut.Close()
			return nil, nil, err
		}
		return tensorOut, nil, nil
	}
	g := &TextGenerator{
		Tokenizer:    data.NewByteTokenizer(),
		ForwardFn:    forward,
		Sampling:     generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1, Seed: 42},
		Limits:       TextLimits{MaxBatchSize: 1, MaxPromptTokens: 16, MaxNewTokens: 4, MaxTotalTokens: 20},
		StopTokenIDs: []int64{1},
	}
	res, err := g.Generate(context.Background(), TextRequest{PromptIDs: []int64{104}, MaxNewTokens: 4})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.GeneratedIDs) != 2 || res.GeneratedIDs[0] != 105 || res.GeneratedIDs[1] != 1 {
		t.Fatalf("GeneratedIDs = %v, want [105 1]", res.GeneratedIDs)
	}
	if res.Text != "b" {
		t.Fatalf("Text = %q, want %q (Decode melewati EOS)", res.Text, "b")
	}
}

// Regresi D3-6: backend ModelRuntime ditutup tepat sekali
// sepanjang lifecycle, termasuk jalur load-gagal lalu Close.
func TestModelRuntimeFailedLoadClosesBackendOnce(t *testing.T) {
	be := &fakeBackend{prepareErr: errors.New("prepare boom")}
	rt, err := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	if err != nil {
		t.Fatal(err)
	}
	if err := rt.Load(context.Background()); err == nil {
		t.Fatal("Load with failing Prepare succeeded, want error")
	}
	if got := be.closeN.Load(); got != 1 {
		t.Fatalf("closeN after failed Load = %d, want 1", got)
	}
	if err := rt.Close(context.Background()); err != nil {
		t.Fatalf("Close after failed Load: %v", err)
	}
	if got := be.closeN.Load(); got != 1 {
		t.Fatalf("closeN after Close = %d, want 1 (backend ditutup tepat sekali)", got)
	}
}
