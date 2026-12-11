package main

import (
	"context"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/inference"
)

// linearScorer adalah model deterministik kecil: dot(weights, input) + bias.
// Contoh ini memakai Session để menunjukkan siklus hidup dan batas antrean,
// bukan untuk mengklaim layanan serving lengkap dengan tokenizer/checkpoint.
type linearScorer struct {
	weights []float32
	bias    float32
}

func (s linearScorer) score(input []float32) (float32, error) {
	if len(input) != len(s.weights) {
		return 0, fmt.Errorf("input length %d does not match weight length %d", len(input), len(s.weights))
	}
	total := s.bias
	for i, value := range input {
		total += s.weights[i] * value
	}
	return total, nil
}

func runInference(out io.Writer) error {
	ctx := context.Background()
	scorer := linearScorer{weights: []float32{1, 2, -1}, bias: 0.5}

	session, err := inference.NewSession(2, 4, func(ctx context.Context, input any) (any, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		values, ok := input.([]float32)
		if !ok {
			return nil, fmt.Errorf("input must be []float32")
		}
		return scorer.score(values)
	})
	if err != nil {
		return fmt.Errorf("NewSession: %w", err)
	}
	if err := session.Start(ctx); err != nil {
		_ = session.Close()
		return fmt.Errorf("start: %w", err)
	}
	fmt.Fprintf(out, "stage=1 status=%s workers=2 queue=4\n", session.Status())

	inputs := [][]float32{
		{1, 2, 3},
		{0, 1, -1},
		{2, 0, 4},
	}
	results := make([]<-chan *inference.Result, 0, len(inputs))
	for i, values := range inputs {
		resultCh, err := session.Submit(ctx, values)
		if err != nil {
			_ = session.Close()
			return fmt.Errorf("submit %d: %w", i+1, err)
		}
		results = append(results, resultCh)
	}

	for i, resultCh := range results {
		result := <-resultCh
		if result == nil || result.Err != nil {
			_ = session.Close()
			if result == nil {
				return fmt.Errorf("result %d is nil", i+1)
			}
			return fmt.Errorf("result %d: %w", i+1, result.Err)
		}
		value, ok := result.Data.(float32)
		if !ok {
			_ = session.Close()
			return fmt.Errorf("result %d has unexpected data type %T", i+1, result.Data)
		}
		fmt.Fprintf(out, "stage=2 id=%d input=%v output=%g\n", result.ID, inputs[i], value)
	}

	if err := session.Stop(); err != nil {
		_ = session.Close()
		return fmt.Errorf("stop: %w", err)
	}
	if err := session.Close(); err != nil {
		return fmt.Errorf("Close: %w", err)
	}
	stats := session.Stats()
	fmt.Fprintf(out, "stage=3 status=%s submitted=%d completed=%d failed=%d rejected=%d active=%d\n",
		session.Status(), stats.RequestsSubmitted, stats.RequestsCompleted,
		stats.RequestsFailed, stats.RequestsRejected, stats.ActiveRequests)
	return nil
}
