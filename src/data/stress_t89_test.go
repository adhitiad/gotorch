package data

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestStressLargeJSONLRecords(t *testing.T) {
	// Rekaman besar tapi masih di bawah batas line/field JSONL.
	big := strings.Repeat("x", 200*1024)
	line := fmt.Sprintf("{\"id\":1,\"payload\":%q}\n", big)
	src := NewJSONLSourceFromReader(strings.NewReader(line + line))
	defer src.Close()
	for i := 0; i < 2; i++ {
		s, err := src.Next(context.Background())
		if err != nil {
			t.Fatalf("Next(%d): %v", i, err)
		}
		v, _ := s.Value("payload")
		if len(v.(string)) != len(big) {
			t.Fatalf("payload len=%d", len(v.(string)))
		}
	}
	if _, err := src.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("expected EOF, got %v", err)
	}

	// Melebihi batas harus ditolak.
	tooBig := strings.Repeat("y", maxJSONLLineBytes+16)
	bad := NewJSONLSourceFromReader(strings.NewReader(fmt.Sprintf("{\"id\":1,\"payload\":%q}\n", tooBig)))
	defer bad.Close()
	if _, err := bad.Next(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

type slowStore struct {
	mu      sync.Mutex
	objects map[string][]byte
	delay   time.Duration
}

func (s *slowStore) Open(ctx context.Context, key string) (io.ReadCloser, error) {
	select {
	case <-time.After(s.delay):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	s.mu.Lock()
	b, ok := s.objects[key]
	s.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("missing %s", key)
	}
	return io.NopCloser(bytes.NewReader(b)), nil
}

func TestStressSlowStorageCancellation(t *testing.T) {
	store := &slowStore{delay: 200 * time.Millisecond, objects: map[string][]byte{"a.jsonl": []byte("{\"id\":1}\n")}}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	_, err := NewJSONLSourceFromObject(ctx, store, "a.jsonl")
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected deadline exceeded, got %v", err)
	}
}

func TestStressConcurrentConsumersSeparateLoaders(t *testing.T) {
	const (
		consumers = 4
		length    = 256
		batchSize = 16
	)
	makeLoader := func() *DataLoader {
		t.Helper()
		dataset := benchDataset(length)
		sampler := fixedSampler{indices: make([]int64, length)}
		for i := range sampler.indices {
			sampler.indices[i] = int64(i)
		}
		batcher, err := NewBatcher(batchSize, KeepLast, DefaultCollate)
		if err != nil {
			t.Fatalf("NewBatcher: %v", err)
		}
		loader, err := NewDataLoader(batcher, dataset, sampler, 2, 4)
		if err != nil {
			t.Fatalf("NewDataLoader: %v", err)
		}
		return loader
	}

	ctx := context.Background()
	var wg sync.WaitGroup
	errCh := make(chan error, consumers)
	for c := 0; c < consumers; c++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			loader := makeLoader()
			it, err := loader.Iterate(ctx)
			if err != nil {
				errCh <- err
				return
			}
			seen := 0
			for {
				batch, err := it.Next(ctx)
				if errors.Is(err, io.EOF) {
					break
				}
				if err != nil {
					_ = it.Close()
					errCh <- err
					return
				}
				seen += batch.Len()
			}
			if err := it.Close(); err != nil {
				errCh <- err
				return
			}
			if seen != length {
				errCh <- fmt.Errorf("consumer saw %d samples, want %d", seen, length)
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

func TestStressLargeRecordCSV(t *testing.T) {
	// Field besar tapi valid di bawah batas CSV.
	big := strings.Repeat("z", 128*1024)
	csv := "id,payload\n1," + big + "\n2,ok\n"
	src, err := NewCSVSourceFromReader(strings.NewReader(csv))
	if err != nil {
		t.Fatalf("NewCSVSourceFromReader: %v", err)
	}
	defer src.Close()
	s, err := src.Next(context.Background())
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	v, _ := s.Value("payload")
	if len(v.(string)) != len(big) {
		t.Fatalf("len=%d", len(v.(string)))
	}
}
