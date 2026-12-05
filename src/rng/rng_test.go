package rng

import (
	"math"
	"sync"
	"testing"
)

func TestDeterministicSeededOutput(t *testing.T) {
	g1 := New(42)
	g2 := New(42)
	for i := 0; i < 100; i++ {
		a := g1.Float64()
		b := g2.Float64()
		if a != b {
			t.Fatalf("draw %d mismatch: %v != %v", i, a, b)
		}
	}
}

func TestIndependentGenerators(t *testing.T) {
	a := New(1)
	b := New(2)
	same := true
	for i := 0; i < 20; i++ {
		if a.Uint64() != b.Uint64() {
			same = false
			break
		}
	}
	if same {
		t.Fatal("different seeds produced identical sequence")
	}

	// independent instances with same seed don't share state
	c := New(99)
	d := New(99)
	_ = c.Float64()
	_ = c.Float64()
	if c.DrawCount() == d.DrawCount() {
		t.Fatal("draw counts should diverge for independent instances")
	}
	if d.Float64() != New(99).Float64() {
		t.Fatal("independent generator mutated by other instance")
	}
}

func TestStateSerializationRestore(t *testing.T) {
	g := New(123)
	for i := 0; i < 10; i++ {
		g.NormFloat64()
	}
	st := g.State()
	b := st.MarshalBinary()
	st2, err := UnmarshalState(b)
	if err != nil {
		t.Fatal(err)
	}
	g2 := FromState(st2)
	for i := 0; i < 20; i++ {
		v1 := g.Uint64()
		v2 := g2.Uint64()
		if v1 != v2 {
			t.Fatalf("restored mismatch at %d: %d != %d", i, v1, v2)
		}
	}
}

func TestPrimitivesValidationAndSanity(t *testing.T) {
	g := New(7)
	if _, err := g.Uniform(1, 0); err == nil {
		t.Fatal("expected invalid uniform bounds")
	}
	if _, err := g.Normal(0, 0); err == nil {
		t.Fatal("expected invalid stddev")
	}
	if _, err := g.Bernoulli(-0.1); err == nil {
		t.Fatal("expected invalid p")
	}
	if _, err := g.IntN(0); err == nil {
		t.Fatal("expected invalid n")
	}

	// sanity: mean/variance roughly in range
	n := 5000
	sum := 0.0
	sumsq := 0.0
	ones := 0
	for i := 0; i < n; i++ {
		v, err := g.Normal(2, 3)
		if err != nil {
			t.Fatal(err)
		}
		sum += v
		sumsq += v * v
		b, err := g.Bernoulli(0.3)
		if err != nil {
			t.Fatal(err)
		}
		if b {
			ones++
		}
	}
	mean := sum / float64(n)
	variance := sumsq/float64(n) - mean*mean
	if math.Abs(mean-2) > 0.2 {
		t.Fatalf("mean out of expected range: %v", mean)
	}
	if math.Abs(variance-9) > 1.5 {
		t.Fatalf("variance out of expected range: %v", variance)
	}
	p := float64(ones) / float64(n)
	if math.Abs(p-0.3) > 0.05 {
		t.Fatalf("bernoulli ratio out of range: %v", p)
	}
}

func TestPermAndShuffleDeterministic(t *testing.T) {
	g1 := New(5)
	g2 := New(5)
	p1, err := g1.Perm(10)
	if err != nil {
		t.Fatal(err)
	}
	p2, err := g2.Perm(10)
	if err != nil {
		t.Fatal(err)
	}
	seen := make([]bool, 10)
	for i := range p1 {
		if p1[i] != p2[i] {
			t.Fatalf("perm mismatch at %d", i)
		}
		if p1[i] < 0 || p1[i] >= 10 || seen[p1[i]] {
			t.Fatalf("invalid permutation: %v", p1)
		}
		seen[p1[i]] = true
	}
}

func TestConcurrentIndependentGeneratorsNoRace(t *testing.T) {
	// No shared mutable global state: each goroutine uses own generator.
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			g := New(seed)
			for j := 0; j < 1000; j++ {
				_ = g.Float64()
				_, _ = g.Bernoulli(0.5)
			}
		}(int64(i))
	}
	wg.Wait()
}
