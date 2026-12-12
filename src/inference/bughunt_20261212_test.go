package inference

import (
	"context"
	"errors"
	"testing"
	"time"
)

// Bug hunt 2026-12-12: MaxBatch sebelumnya tidak ditegakkan (Infer
// melewati antrean) dan Stats tidak pernah diperbarui.
func TestModelSessionEnforcesMaxBatchAndStats(t *testing.T) {
	model := &stubLoadedModel{
		desc: &ModelDescriptor{ID: "x", Kind: "decoder-only", Format: ModelFormatGGUF, VocabularySize: 1, HiddenSize: 1, Layers: 1, QueryHeads: 1, MaxPositionEmbeddings: 1},
		man:  &ModelManifest{Architecture: "x", DescriptorID: "x", DescriptorVersion: 1, InferenceModes: []string{"forward"}},
	}
	s, err := NewModelSession(model, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	if err := s.SetInferFunc(func(ctx context.Context, input any) (any, error) {
		select {
		case started <- struct{}{}:
		default:
		}
		<-release
		return input, nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}

	firstDone := make(chan error, 1)
	go func() {
		_, err := s.Infer(context.Background(), "first")
		firstDone <- err
	}()
	<-started

	ctx2, cancel2 := context.WithCancel(context.Background())
	secondDone := make(chan error, 1)
	go func() {
		_, err := s.Infer(ctx2, "second")
		secondDone <- err
	}()
	select {
	case err := <-secondDone:
		t.Fatalf("second Infer returned %v while MaxBatch=1 slot occupied, want it to block", err)
	case <-time.After(100 * time.Millisecond):
	}
	cancel2()
	select {
	case err := <-secondDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("second Infer error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("second Infer did not return after cancel")
	}

	close(release)
	if err := <-firstDone; err != nil {
		t.Fatalf("first Infer: %v", err)
	}
	stats := s.Stats()
	if stats.RequestsSubmitted != 1 || stats.RequestsCompleted != 1 {
		t.Fatalf("stats = %+v, want Submitted=1 Completed=1", stats)
	}
	if stats.ActiveRequests != 0 {
		t.Fatalf("stats.ActiveRequests = %d, want 0", stats.ActiveRequests)
	}
	if stats.RequestsRejected < 1 {
		t.Fatalf("stats.RequestsRejected = %d, want >=1", stats.RequestsRejected)
	}
}
