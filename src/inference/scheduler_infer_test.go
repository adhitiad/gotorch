package inference

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// peakInfer mencatat konkurensi maksimum InferFunc stub dan mendeteksi
// pencampuran grup kunci yang aktif bersamaan (label stub berbentuk
// "<grup>-<indeks>"). Label "blocker" menahan worker pertama agar anggota
// batch berikutnya pasti sudah terantre saat pembentukan batch dimulai
// (deterministik, tanpa timing).
type peakInfer struct {
	gate    chan struct{}
	entered chan struct{}
	current atomic.Int64
	peak    atomic.Int64
	once    atomic.Bool
	delay   time.Duration

	mu        sync.Mutex
	active    map[string]int
	mixedSeen bool
}

func (p *peakInfer) infer(ctx context.Context, input any) (any, error) {
	label, _ := input.(string)
	if label == "blocker" {
		if p.once.CompareAndSwap(false, true) {
			close(p.entered)
		}
		select {
		case <-p.gate:
			return input, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	group := label
	for i := 0; i < len(label); i++ {
		if label[i] == '-' {
			group = label[:i]
			break
		}
	}
	p.mu.Lock()
	if p.active == nil {
		p.active = map[string]int{}
	}
	for other := range p.active {
		if other != group && p.active[other] > 0 {
			p.mixedSeen = true
		}
	}
	p.active[group]++
	p.mu.Unlock()

	cur := p.current.Add(1)
	for {
		old := p.peak.Load()
		if cur <= old || p.peak.CompareAndSwap(old, cur) {
			break
		}
	}
	if p.delay > 0 {
		select {
		case <-time.After(p.delay):
		case <-ctx.Done():
			p.leaveGroup(group)
			return nil, ctx.Err()
		}
	}
	p.leaveGroup(group)
	return input, nil
}

func (p *peakInfer) leaveGroup(group string) {
	p.mu.Lock()
	if p.active != nil {
		p.active[group]--
	}
	p.mu.Unlock()
	p.current.Add(-1)
}

func (p *peakInfer) mixed() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.mixedSeen
}

func schedulerKeyFn(meta RequestMeta) CompatibilityKey {
	return CompatibilityKey{ModelRevision: meta.ModelKey, Tenant: meta.Tenant}
}

func submitAndWait(t *testing.T, s *RequestScheduler, ctx context.Context, input any, meta RequestMeta) *Result {
	t.Helper()
	ch, err := s.SubmitRequest(ctx, input, meta)
	if err != nil {
		t.Fatalf("SubmitRequest %v: %v", input, err)
	}
	select {
	case res := <-ch:
		return res
	case <-time.After(10 * time.Second):
		t.Fatalf("timeout waiting result for %v", input)
		return nil
	}
}

// runBatchPeakScenario menjalankan skenario blocker→batch dengan satu
// worker dan mengembalikan konkurensi puncak InferFunc. Label request
// berbentuk "<grup>-<indeks>" dengan grup sama dengan ModelKey.
func runBatchPeakScenario(t *testing.T, concurrent bool, keys []string) (int64, bool) {
	t.Helper()
	stub := &peakInfer{gate: make(chan struct{}), entered: make(chan struct{}), delay: 50 * time.Millisecond}
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 16}, stub.infer)
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.EnableContinuousBatching(ContinuousBatchConfig{
		Enabled: true, MaxBatchSize: 8, ExecuteConcurrent: concurrent,
	}, schedulerKeyFn); err != nil {
		t.Fatalf("EnableContinuousBatching: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	blockerCh, err := s.SubmitRequest(context.Background(), "blocker", RequestMeta{ModelKey: "blocker"})
	if err != nil {
		t.Fatalf("submit blocker: %v", err)
	}
	select {
	case <-stub.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("blocker infer never entered")
	}
	results := make([]<-chan *Result, 0, len(keys))
	for i, key := range keys {
		ch, err := s.SubmitRequest(context.Background(), fmt.Sprintf("%s-%d", key, i), RequestMeta{ModelKey: key})
		if err != nil {
			t.Fatalf("submit %d: %v", i, err)
		}
		results = append(results, ch)
	}
	close(stub.gate)
	if res := <-blockerCh; res.Err != nil {
		t.Fatalf("blocker result: %v", res.Err)
	}
	for i, ch := range results {
		select {
		case res := <-ch:
			if res.Err != nil {
				t.Fatalf("request %d: %v", i, res.Err)
			}
		case <-time.After(10 * time.Second):
			t.Fatalf("timeout request %d", i)
		}
	}
	return stub.peak.Load(), stub.mixed()
}

func TestSchedulerBatchExecutionSequentialVsConcurrent(t *testing.T) {
	keys := []string{"a", "a", "a", "a"}
	if peak, mixed := runBatchPeakScenario(t, false, keys); peak != 1 || mixed {
		t.Fatalf("sequential batch peak=%d mixed=%v, want 1/false", peak, mixed)
	}
	// Pool konkuren dibatasi batchConcurrency (cadangan thread §12):
	// di runner CI 4 vCPU peak yang benar adalah pool itu, bukan ukuran
	// batch penuh. Harapan dihitung dari kebijakan yang sama.
	wantPeak := int64(batchConcurrency(len(keys)))
	if peak, mixed := runBatchPeakScenario(t, true, keys); peak != wantPeak || mixed {
		t.Fatalf("concurrent batch peak=%d mixed=%v, want %d/false (bounded pool, one compatible batch)", peak, mixed, wantPeak)
	}
}

func TestSchedulerBatchIncompatibleNeverBatched(t *testing.T) {
	// Key bergantian a/b/a/b: grouping hanya boleh memasangkan request
	// se-key (setelah pushback, pasangan b/b dan a/a terbentuk), tidak
	// pernah mencampur key dalam eksekusi bersamaan.
	keys := []string{"a", "b", "a", "b"}
	peak, mixed := runBatchPeakScenario(t, true, keys)
	if mixed {
		t.Fatalf("incompatible keys executed concurrently (peak=%d): cross-key batching occurred", peak)
	}
	if peak != 2 {
		t.Fatalf("incompatible alternation peak = %d, want 2 (same-key pairs only)", peak)
	}
}

func TestSchedulerAdapterGGUFEndToEnd(t *testing.T) {
	model := loadMinimalGGUFModelForKV(t)
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:           TextLimits{MaxBatchSize: 1, MaxPromptTokens: 8, MaxNewTokens: 4, MaxTotalTokens: 8},
		Sampling:         defaultSampling(),
		PrefillChunkSize: 2,
	})
	if err != nil {
		t.Fatalf("NewGGUFGenerator: %v", err)
	}
	defer gen.Close()

	prompts := [][]int64{{1, 2, 3}, {3, 2, 1}, {0, 1}, {2, 2, 2, 2}}
	references := make([][]int64, len(prompts))
	for i, prompt := range prompts {
		ref, err := gen.GenerateIDs(context.Background(), prompt)
		if err != nil {
			t.Fatalf("reference %d: %v", i, err)
		}
		references[i] = ref.GeneratedIDs
	}

	s, err := NewRequestScheduler(SchedulerConfig{Workers: 2, QueueSize: 16}, gen.InferFunc())
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.EnableContinuousBatching(ContinuousBatchConfig{Enabled: true, MaxBatchSize: 4, ExecuteConcurrent: true}, schedulerKeyFn); err != nil {
		t.Fatalf("EnableContinuousBatching: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	for i, prompt := range prompts {
		meta := RequestMeta{ModelKey: "llama", Cost: CostEstimate{PromptTokens: len(prompt), MaxNewTokens: 4, TotalTokens: len(prompt) + 4}}
		res := submitAndWait(t, s, context.Background(), prompt, meta)
		if res.Err != nil {
			t.Fatalf("scheduled %d: %v", i, res.Err)
		}
		out, ok := res.Data.(*TextResult)
		if !ok {
			t.Fatalf("scheduled %d result type %T, want *TextResult", i, res.Data)
		}
		if len(out.GeneratedIDs) != len(references[i]) {
			t.Fatalf("scheduled %d tokens %v, want %v", i, out.GeneratedIDs, references[i])
		}
		for j := range references[i] {
			if out.GeneratedIDs[j] != references[i][j] {
				t.Fatalf("scheduled %d token %d = %d, want %d", i, j, out.GeneratedIDs[j], references[i][j])
			}
		}
	}

	// Input salah tipe ditolak eksplisit oleh adapter.
	bad := submitAndWait(t, s, context.Background(), "not-token-ids", RequestMeta{ModelKey: "llama"})
	if !errors.Is(bad.Err, errs.ErrInvalidArgument) {
		t.Fatalf("bad input type: got %v, want ErrInvalidArgument", bad.Err)
	}
}

// TestSchedulerEnableBatchingConcurrentToggle adalah regresi data race:
// EnableContinuousBatching menulis batchCfg di bawah mu sementara worker
// lama membaca ExecuteConcurrent setelah Unlock. Dengan -race test ini
// gagal pada kode lama dan lulus setelah capture di bawah lock.
func TestSchedulerEnableBatchingConcurrentToggle(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 2, QueueSize: 64}, func(_ context.Context, input any) (any, error) {
		return input, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.EnableContinuousBatching(ContinuousBatchConfig{Enabled: true, MaxBatchSize: 4}, schedulerKeyFn); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			default:
				_ = s.EnableContinuousBatching(ContinuousBatchConfig{Enabled: true, MaxBatchSize: 4, ExecuteConcurrent: true}, schedulerKeyFn)
			}
		}
	}()
	for i := 0; i < 20; i++ {
		res := submitAndWait(t, s, context.Background(), fmt.Sprintf("a-%d", i), RequestMeta{ModelKey: "a"})
		if res.Err != nil {
			close(stop)
			<-done
			t.Fatalf("request %d: %v", i, res.Err)
		}
	}
	close(stop)
	<-done
}

func TestSchedulerAdapterCancellationIsolation(t *testing.T) {
	infer := func(ctx context.Context, input any) (any, error) {
		if input.(string) == "slow" {
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return input, nil
	}
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 2, QueueSize: 8}, infer)
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	ctx, cancel := context.WithCancel(context.Background())
	slowCh, err := s.SubmitRequest(ctx, "slow", RequestMeta{ModelKey: "m"})
	if err != nil {
		t.Fatalf("submit slow: %v", err)
	}
	fastCh, err := s.SubmitRequest(context.Background(), "fast", RequestMeta{ModelKey: "m"})
	if err != nil {
		t.Fatalf("submit fast: %v", err)
	}
	cancel()
	select {
	case res := <-slowCh:
		if !errors.Is(res.Err, context.Canceled) {
			t.Fatalf("slow cancelled result err = %v, want context.Canceled", res.Err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting cancelled result")
	}
	select {
	case res := <-fastCh:
		if res.Err != nil || res.Data.(string) != "fast" {
			t.Fatalf("sibling result = %+v, want fast success unaffected by cancellation", res)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting sibling result")
	}
}
