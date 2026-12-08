package inference

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRequestSchedulerAdaptiveAdmission(t *testing.T) {
	// MaxQueue 10 but adaptive min 1 under high memory pressure should tighten.
	s, err := NewRequestSchedulerWithAdmission(SchedulerConfig{Workers: 1, QueueSize: 10}, AdmissionConfig{MaxQueue: 10, MaxActiveRequests: 10, MaxReservedKVBytes: 100, Adaptive: true, AdaptiveMinQueue: 1}, func(ctx context.Context, in any) (any, error) { return in, nil })
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	// fill pressure close to budget so adaptive limit becomes small
	_, err = s.SubmitRequest(context.Background(), 1, RequestMeta{Cost: CostEstimate{KVBytes: 99, PromptTokens: 1, MaxNewTokens: 1}})
	if err != nil {
		t.Fatalf("submit1: %v", err)
	}
	// second should be rejected by KV budget/adaptive pressure path
	_, err = s.SubmitRequest(context.Background(), 2, RequestMeta{Cost: CostEstimate{KVBytes: 99, PromptTokens: 1, MaxNewTokens: 1}})
	if err == nil || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected adaptive/budget rejection, got %v", err)
	}
}
