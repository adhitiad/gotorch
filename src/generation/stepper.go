package generation

import (
	"context"
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
)

// stepState adalah satu stream generation yang dapat dilangkah satu iteration
// per panggilan. Ini fondasi iteration-level batching (T49.10 slice 1):
// GenerateStream memakai stepper yang sama sehingga perilakunya identik
// dengan loop lama. API ini internal (huruf kecil) sampai loop batching di
// scheduler memakainya.
type stepState struct {
	g              *Generator
	ctx            context.Context
	stop           StopCondition
	emit           func(GenerationResult) error
	policy         CachePolicy
	cache          *KVCache
	promptIDs      []int64
	inputIDs       []int64
	generated      []int64
	results        []GenerationResult
	prefillChunked bool
	finished       bool
}

// newStepState memvalidasi generator/konfigurasi, menyiapkan cache stream, dan
// melakukan seeding prefix cache. Semua validasi dan error identik dengan
// GenerateStream lama.
func newStepState(g *Generator, ctx context.Context, promptIDs []int64, stop StopCondition, emit func(GenerationResult) error) (*stepState, error) {
	if g == nil || g.ForwardFn == nil {
		return nil, fmt.Errorf("%w: generator atau forward function tidak diinisialisasi", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if stop == nil {
		return nil, fmt.Errorf("%w: stop condition must not be nil", errs.ErrInvalidArgument)
	}
	if g.MaxNewTokens < 0 {
		return nil, fmt.Errorf("%w: MaxNewTokens %d must not be negative", errs.ErrInvalidArgument, g.MaxNewTokens)
	}
	if g.NumCacheLayers < 0 {
		return nil, fmt.Errorf("%w: NumCacheLayers %d must not be negative", errs.ErrInvalidArgument, g.NumCacheLayers)
	}
	if g.PrefillChunkSize < 0 {
		return nil, fmt.Errorf("%w: PrefillChunkSize %d must not be negative", errs.ErrInvalidArgument, g.PrefillChunkSize)
	}
	if g.BlockAllocator != nil && g.CachePolicy.Budget != nil {
		return nil, fmt.Errorf("%w: BlockAllocator cannot be combined with CachePolicy.Budget", errs.ErrInvalidArgument)
	}
	if err := g.Config.Validate(); err != nil {
		return nil, err
	}
	if err := g.CachePolicy.Validate(); err != nil {
		return nil, err
	}
	policy := g.CachePolicy.normalized()
	if g.RNG == nil {
		g.RNG = rand.New(rand.NewSource(42))
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	var cache *KVCache
	var err error
	if g.BlockAllocator != nil {
		cache, err = NewKVCacheWithBlockAllocator(g.NumCacheLayers, policy, g.BlockAllocator)
	} else {
		cache, err = NewKVCacheWithPolicy(g.NumCacheLayers, policy)
	}
	if err != nil {
		return nil, err
	}
	inputIDs := make([]int64, len(promptIDs))
	copy(inputIDs, promptIDs)
	if g.PrefixCache != nil {
		if seeded, n, ok := g.prefixCacheGetLongest(promptIDs); ok {
			_ = cache.Close()
			cache = seeded
			cache.maxSeqLen = policy.Capacity
			cache.policy = policy
			inputIDs = append([]int64(nil), promptIDs[n:]...)
		}
	}
	return &stepState{
		g:         g,
		ctx:       ctx,
		stop:      stop,
		emit:      emit,
		policy:    policy,
		cache:     cache,
		promptIDs: promptIDs,
		inputIDs:  inputIDs,
	}, nil
}

// Close melepas cache stream. Idempotent.
func (s *stepState) Close() error {
	if s == nil || s.cache == nil {
		return nil
	}
	err := s.cache.Close()
	s.cache = nil
	return err
}

// Results mengembalikan token yang sudah dihasilkan (tidak menyalin).
func (s *stepState) Results() []GenerationResult { return s.results }

// Done melaporkan apakah generation sudah berhenti karena stop/MaxNewTokens.
func (s *stepState) Done() bool { return s.finished }

// Step menjalankan satu iteration generation (chunked prefill bila berlaku,
// lalu satu forward + sampling + emit + cek stop). done=true berarti selesai.
// Urutan operasi dan semantik error identik dengan loop GenerateStream lama.
func (s *stepState) Step() (done bool, err error) {
	if s.finished {
		return true, nil
	}
	g := s.g
	if err := s.ctx.Err(); err != nil {
		return false, err
	}
	// Chunked prefill: proses prompt panjang bertahap saat belum ada token output.
	if !s.prefillChunked && len(s.generated) == 0 && g.PrefillChunkSize > 0 && len(s.inputIDs) > g.PrefillChunkSize {
		for start := 0; start+g.PrefillChunkSize < len(s.inputIDs); start += g.PrefillChunkSize {
			if err := s.ctx.Err(); err != nil {
				return false, err
			}
			end := start + g.PrefillChunkSize
			chunk := s.inputIDs[start:end]
			if err := prepareCache(s.cache, s.policy, len(chunk)); err != nil {
				return false, err
			}
			var l *tensor.Tensor
			var nc *KVCache
			var ferr error
			s.ctx, l, nc, ferr = g.forwardTraced(s.ctx, observability.StagePrefill, chunk, s.cache)
			if ferr != nil {
				return false, fmt.Errorf("%w: forward gagal: %w", errs.ErrInvalidState, ferr)
			}
			if l != nil {
				_ = l.Close()
			}
			if nc != nil && nc != s.cache {
				s.cache.Close()
				s.cache = nc
			}
			if end+g.PrefillChunkSize >= len(s.inputIDs) {
				s.inputIDs = append([]int64(nil), s.inputIDs[end:]...)
				break
			}
		}
		if len(s.inputIDs) == 0 {
			return false, fmt.Errorf("%w: empty prefill chunk state", errs.ErrInvalidState)
		}
		s.prefillChunked = true
	}
	if err := prepareCache(s.cache, s.policy, len(s.inputIDs)); err != nil {
		return false, err
	}
	forwardStage := observability.StageDecode
	if len(s.generated) == 0 {
		forwardStage = observability.StagePrefill
	}
	var logits *tensor.Tensor
	var newCache *KVCache
	var ferr error
	s.ctx, logits, newCache, ferr = g.forwardTraced(s.ctx, forwardStage, s.inputIDs, s.cache)
	if ferr != nil {
		return false, fmt.Errorf("%w: forward gagal: %w", errs.ErrInvalidState, ferr)
	}
	if newCache != nil && newCache != s.cache {
		s.cache.Close()
		s.cache = newCache
	}
	if g.PrefixCache != nil && len(s.generated) == 0 {
		g.prefixCachePut(s.promptIDs, s.cache)
	}
	lastLogits, err := sliceLastLogits(logits)
	if logits != nil {
		_ = logits.Close()
	}
	if err != nil {
		return false, err
	}
	if g.Config.RepetitionPenalty != 1.0 && len(s.generated) > 0 {
		applyRepetitionPenalty(lastLogits, s.generated, g.Config.RepetitionPenalty)
	}
	tokenID, logProb, err := sampleLogits(lastLogits, g.Config, g.RNG)
	if err != nil {
		return false, err
	}
	tokenStr := ""
	if g.TokenToString != nil {
		tokenStr = g.TokenToString(tokenID)
	}
	result := GenerationResult{TokenID: tokenID, Token: tokenStr, LogProb: logProb}
	s.results = append(s.results, result)
	s.generated = append(s.generated, tokenID)
	if s.emit != nil {
		if err := s.emit(result); err != nil {
			return false, fmt.Errorf("%w: emit token: %w", errs.ErrInvalidState, err)
		}
	}
	if s.stop(tokenID, tokenStr, s.generated) {
		s.finished = true
		return true, nil
	}
	if g.MaxNewTokens > 0 && len(s.generated) >= g.MaxNewTokens {
		s.finished = true
		return true, nil
	}
	s.inputIDs = []int64{tokenID}
	return false, nil
}
