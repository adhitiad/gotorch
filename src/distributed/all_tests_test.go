package distributed

import (
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

var _ = time.Second

func TestDistributedSamplerNew(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if s.WorldSize != 4 {
		t.Fatalf("WorldSize = %d, want 4", s.WorldSize)
	}
	if s.Rank != 0 {
		t.Fatalf("Rank = %d, want 0", s.Rank)
	}
	if s.NumData != 100 {
		t.Fatalf("NumData = %d, want 100", s.NumData)
	}
	if s.Strategy != ShardContiguous {
		t.Fatalf("Strategy = %v, want contiguous", s.Strategy)
	}
	if s.Seed != 42 {
		t.Fatalf("Seed = %d, want 42", s.Seed)
	}
	if !s.Shuffle {
		t.Fatal("Shuffle should be true")
	}
	if s.DropLast {
		t.Fatal("DropLast should be false")
	}
}

func TestDistributedSamplerNewInvalid(t *testing.T) {
	var err error
	if _, err = NewDistributedSampler(0, 0, 100, ShardContiguous, 42, true, false); err == nil {
		t.Fatal("zero world size should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
	if _, err = NewDistributedSampler(4, -1, 100, ShardContiguous, 42, true, false); err == nil {
		t.Fatal("negative rank should fail")
	}
	if _, err = NewDistributedSampler(4, 4, 100, ShardContiguous, 42, true, false); err == nil {
		t.Fatal("rank >= world size should fail")
	}
	if _, err = NewDistributedSampler(4, 0, -1, ShardContiguous, 42, true, false); err == nil {
		t.Fatal("negative num data should fail")
	}
}

func TestDistributedSamplerIndicesContiguous(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices := s.Indices()
	if len(indices) != 25 {
		t.Fatalf("indices length = %d, want 25", len(indices))
	}
	for i, idx := range indices {
		if idx != i {
			t.Fatalf("indices[%d] = %d, want %d", i, idx, i)
		}
	}

	s1, err := NewDistributedSampler(4, 1, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices1 := s1.Indices()
	if len(indices1) != 25 {
		t.Fatalf("indices length = %d, want 25", len(indices1))
	}
	for i, idx := range indices1 {
		if idx != i+25 {
			t.Fatalf("indices[%d] = %d, want %d", i, idx, i+25)
		}
	}

	s3, err := NewDistributedSampler(4, 3, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices3 := s3.Indices()
	if len(indices3) != 25 {
		t.Fatalf("indices length = %d, want 25", len(indices3))
	}
	for i, idx := range indices3 {
		if idx != i+75 {
			t.Fatalf("indices[%d] = %d, want %d", i, idx, i+75)
		}
	}
}

func TestDistributedSamplerIndicesInterleaved(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 100, ShardInterleaved, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices := s.Indices()
	if len(indices) != 25 {
		t.Fatalf("indices length = %d, want 25", len(indices))
	}
	for i, idx := range indices {
		if idx != i*4 {
			t.Fatalf("indices[%d] = %d, want %d", i, idx, i*4)
		}
	}

	s1, err := NewDistributedSampler(4, 1, 100, ShardInterleaved, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices1 := s1.Indices()
	if len(indices1) != 25 {
		t.Fatalf("indices length = %d, want 25", len(indices1))
	}
	for i, idx := range indices1 {
		if idx != i*4+1 {
			t.Fatalf("indices[%d] = %d, want %d", i, idx, i*4+1)
		}
	}
}

func TestDistributedSamplerNoOverlap(t *testing.T) {
	worldSize := 4
	numData := 100

	allIndices := make(map[int]bool)
	for rank := 0; rank < worldSize; rank++ {
		s, err := NewDistributedSampler(worldSize, rank, numData, ShardContiguous, 42, false, false)
		if err != nil {
			t.Fatalf("NewDistributedSampler: %v", err)
		}
		indices := s.Indices()
		for _, idx := range indices {
			if allIndices[idx] {
				t.Fatalf("index %d duplicated across workers", idx)
			}
			allIndices[idx] = true
		}
	}

	for i := 0; i < numData; i++ {
		if !allIndices[i] {
			t.Fatalf("index %d missing from all workers", i)
		}
	}
}

func TestDistributedSamplerShuffleDeterministic(t *testing.T) {
	s1, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	s2, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	indices1 := s1.Indices()
	indices2 := s2.Indices()

	if len(indices1) != len(indices2) {
		t.Fatalf("indices length mismatch: %d vs %d", len(indices1), len(indices2))
	}
	for i := 0; i < len(indices1); i++ {
		if indices1[i] != indices2[i] {
			t.Fatalf("indices[%d] = %d, want %d", i, indices1[i], indices2[i])
		}
	}
}

func TestDistributedSamplerShuffleDifferentSeed(t *testing.T) {
	s1, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	s2, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 43, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	indices1 := s1.Indices()
	indices2 := s2.Indices()

	same := true
	for i := 0; i < len(indices1); i++ {
		if indices1[i] != indices2[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("different seeds should produce different order")
	}
}

func TestDistributedSamplerDropLast(t *testing.T) {
	s, err := NewDistributedSampler(3, 0, 100, ShardContiguous, 42, false, true)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices := s.Indices()
	effectiveNumData := 99            // 100 - (100 % 3) = 99
	perWorker := effectiveNumData / 3 // 33
	if len(indices) != perWorker {
		t.Fatalf("indices length = %d, want %d", len(indices), perWorker)
	}
	for _, idx := range indices {
		if idx >= effectiveNumData {
			t.Fatalf("index %d >= effective num data %d", idx, effectiveNumData)
		}
	}
}

func TestDistributedSamplerNoDropLast(t *testing.T) {
	s, err := NewDistributedSampler(3, 0, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices := s.Indices()
	if len(indices) != 34 {
		t.Fatalf("indices length = %d, want 34", len(indices))
	}
	allIndices := make(map[int]bool)
	for _, idx := range indices {
		allIndices[idx] = true
	}
	if len(allIndices) != 34 {
		t.Fatalf("unique indices = %d, want 34", len(allIndices))
	}
}

func TestDistributedSamplerNumSamples(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if s.NumSamples() != 25 {
		t.Fatalf("NumSamples = %d, want 25", s.NumSamples())
	}

	s1, err := NewDistributedSampler(3, 0, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if s1.NumSamples() != 34 {
		t.Fatalf("NumSamples = %d, want 34", s1.NumSamples())
	}

	s2, err := NewDistributedSampler(3, 1, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if s2.NumSamples() != 33 {
		t.Fatalf("NumSamples = %d, want 33", s2.NumSamples())
	}
}

func TestDistributedSamplerSetEpoch(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	indices1 := s.Indices()
	s.SetEpoch(1)
	indices2 := s.Indices()

	same := true
	for i := 0; i < len(indices1); i++ {
		if indices1[i] != indices2[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("different epochs should produce different order with shuffle")
	}
}

func TestDistributedSamplerVerify(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 100, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if err := s.Verify(); err != nil {
		t.Fatalf("Verify: %v", err)
	}

	s2 := &DistributedSampler{WorldSize: 0}
	err = s2.Verify()
	if err == nil {
		t.Fatal("zero world size should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	s3 := &DistributedSampler{WorldSize: 4, Rank: 4}
	err = s3.Verify()
	if err == nil {
		t.Fatal("rank >= world size should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}

	s4 := &DistributedSampler{WorldSize: 4, Rank: 0, NumData: -1}
	err = s4.Verify()
	if err == nil {
		t.Fatal("negative num data should fail")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

func TestDistributedSamplerEmptyData(t *testing.T) {
	s, err := NewDistributedSampler(4, 0, 0, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	indices := s.Indices()
	if len(indices) != 0 {
		t.Fatalf("indices length = %d, want 0", len(indices))
	}
	if s.NumSamples() != 0 {
		t.Fatalf("NumSamples = %d, want 0", s.NumSamples())
	}
}
