package distributed

import (
	"slices"
	"testing"
)

// TestDistributedSamplerGoldenFixtures mengunci pemetaan shard deterministik
// untuk strategi dan distribusi sisa yang tidak rata. Nilai ekspektasi
// dihitung manual dari kontrak partitioning (contiguous: sisa dibagikan ke
// rank awal; interleaved: round-robin; DropLast: sisa dibuang).
func TestDistributedSamplerGoldenFixtures(t *testing.T) {
	cases := []struct {
		name     string
		numData  int
		world    int
		strategy DistributedSamplerStrategy
		dropLast bool
		want     [][]int
	}{
		{name: "contiguous 7/2", numData: 7, world: 2, strategy: ShardContiguous, want: [][]int{{0, 1, 2, 3}, {4, 5, 6}}},
		{name: "contiguous 7/3", numData: 7, world: 3, strategy: ShardContiguous, want: [][]int{{0, 1, 2}, {3, 4}, {5, 6}}},
		{name: "interleaved 7/2", numData: 7, world: 2, strategy: ShardInterleaved, want: [][]int{{0, 2, 4, 6}, {1, 3, 5}}},
		{name: "interleaved 7/3", numData: 7, world: 3, strategy: ShardInterleaved, want: [][]int{{0, 3, 6}, {1, 4}, {2, 5}}},
		{name: "dropLast contiguous 7/2", numData: 7, world: 2, strategy: ShardContiguous, dropLast: true, want: [][]int{{0, 1, 2}, {3, 4, 5}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for rank := 0; rank < tc.world; rank++ {
				sampler, err := NewDistributedSampler(tc.world, rank, tc.numData, tc.strategy, 42, false, tc.dropLast)
				if err != nil {
					t.Fatalf("NewDistributedSampler rank %d: %v", rank, err)
				}
				if err := sampler.Verify(); err != nil {
					t.Fatalf("Verify rank %d: %v", rank, err)
				}
				got := sampler.Indices()
				if !slices.Equal(got, tc.want[rank]) {
					t.Fatalf("rank %d indices = %v, want %v", rank, got, tc.want[rank])
				}
				if sampler.NumSamples() != len(tc.want[rank]) {
					t.Fatalf("rank %d NumSamples = %d, want %d", rank, sampler.NumSamples(), len(tc.want[rank]))
				}
			}
		})
	}

	for rank := 0; rank < 3; rank++ {
		sampler, err := NewDistributedSampler(3, rank, 0, ShardContiguous, 42, true, false)
		if err != nil {
			t.Fatalf("NewDistributedSampler kosong rank %d: %v", rank, err)
		}
		if got := sampler.Indices(); len(got) != 0 {
			t.Fatalf("rank %d dataset kosong menghasilkan %v", rank, got)
		}
	}
}

func TestDistributedSamplerEpochProperties(t *testing.T) {
	const numData = 11
	const world = 3
	mkSampler := func(t *testing.T, rank int, epoch int64) *DistributedSampler {
		t.Helper()
		sampler, err := NewDistributedSampler(world, rank, numData, ShardContiguous, 42, true, false)
		if err != nil {
			t.Fatalf("NewDistributedSampler rank %d: %v", rank, err)
		}
		sampler.SetEpoch(epoch)
		return sampler
	}
	unionComplete := func(t *testing.T, epoch int64) map[int]int {
		t.Helper()
		counts := make(map[int]int)
		for rank := 0; rank < world; rank++ {
			for _, index := range mkSampler(t, rank, epoch).Indices() {
				counts[index]++
				if counts[index] > 1 {
					t.Fatalf("indeks %d muncul lebih dari sekali pada epok %d", index, epoch)
				}
			}
		}
		if len(counts) != numData {
			t.Fatalf("epok %d gabungan tidak lengkap: %d unik, want %d", epoch, len(counts), numData)
		}
		return counts
	}
	_ = unionComplete(t, 0)
	_ = unionComplete(t, 1)

	epoch0 := mkSampler(t, 0, 0).Indices()
	epoch1 := mkSampler(t, 0, 1).Indices()
	if slices.Equal(epoch0, epoch1) {
		t.Fatalf("epok 0 dan 1 menghasilkan urutan rank 0 yang sama: %v", epoch0)
	}

	// SetEpoch idempoten dan restart reproduktibel.
	sampler := mkSampler(t, 0, 1)
	first := sampler.Indices()
	sampler.SetEpoch(1)
	second := sampler.Indices()
	if !slices.Equal(first, second) {
		t.Fatalf("SetEpoch(1) kedua mengubah urutan: %v vs %v", first, second)
	}
	restarted := mkSampler(t, 0, 1).Indices()
	if !slices.Equal(first, restarted) {
		t.Fatalf("restart tidak reproduktibel: %v vs %v", first, restarted)
	}
	// Ukuran shard contiguous tidak rata: [4 4 3].
	for rank, wantSize := range []int{4, 4, 3} {
		if got := mkSampler(t, rank, 1).NumSamples(); got != wantSize {
			t.Fatalf("rank %d NumSamples = %d, want %d", rank, got, wantSize)
		}
	}
}
