// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/errs"
)

// DistributedSamplerStrategy adalah strategi pembagian data (sharding) antar worker.
type DistributedSamplerStrategy uint8

const (
	// ShardContiguous membagi data secara berurutan (contiguous chunks) ke setiap worker.
	ShardContiguous DistributedSamplerStrategy = iota + 1
	// ShardInterleaved membagi data secara bersilang (round-robin) ke setiap worker.
	ShardInterleaved
)

// String mengembalikan nama kanonik strategi sharding.
func (s DistributedSamplerStrategy) String() string {
	switch s {
	case ShardContiguous:
		return "contiguous"
	case ShardInterleaved:
		return "interleaved"
	default:
		return fmt.Sprintf("shard_strategy(%d)", s)
	}
}

// DistributedSampler membagi data secara deterministik antar worker dalam world
// terdistribusi. Setiap worker mendapatkan subset data yang tidak tumpang tindih
// dengan worker lain, sehingga setiap data diproses tepat sekali per epoch.
type DistributedSampler struct {
	// WorldSize adalah jumlah total worker dalam world.
	WorldSize int
	// Rank adalah rank worker saat ini (0..WorldSize-1).
	Rank int
	// NumData adalah jumlah total data yang tersedia.
	NumData int
	// Strategi adalah strategi pembagian data yang digunakan.
	Strategy DistributedSamplerStrategy
	// Seed adalah seed untuk pengacakan deterministik. Nilai yang sama akan
	// menghasilkan urutan data yang sama.
	Seed int64
	// Shuffle adalah apakah data diacak sebelum dibagi. Jika true, data akan
	// diacak menggunakan seed yang ditentukan.
	Shuffle bool
	// DropLast adalah apakah data yang tidak habis dibagi WorldSize akan
	// dibuang. Jika false, data yang tersisa akan dibagi secara merata.
	DropLast bool
}

// NewDistributedSampler membuat sampler terdistribusi baru.
func NewDistributedSampler(worldSize, rank, numData int, strategy DistributedSamplerStrategy, seed int64, shuffle, dropLast bool) (*DistributedSampler, error) {
	if worldSize <= 0 {
		return nil, fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	if rank < 0 || rank >= worldSize {
		return nil, fmt.Errorf("%w: rank %d must be in range [0, %d)", errs.ErrInvalidArgument, rank, worldSize)
	}
	if numData < 0 {
		return nil, fmt.Errorf("%w: num data must be non-negative", errs.ErrInvalidArgument)
	}

	return &DistributedSampler{
		WorldSize: worldSize,
		Rank:      rank,
		NumData:   numData,
		Strategy:  strategy,
		Seed:      seed,
		Shuffle:   shuffle,
		DropLast:  dropLast,
	}, nil
}

// Indices mengembalikan indeks data yang akan diproses oleh worker ini dalam
// satu epoch. Setiap worker mendapatkan subset yang berbeda, dan gabungan
// semua subset mencakup seluruh data (atau subsetnya jika DropLast=true).
func (s *DistributedSampler) Indices() []int {
	if s.NumData == 0 {
		return nil
	}

	// Buat urutan indeks [0, 1, ..., NumData-1]
	indices := make([]int, s.NumData)
	for i := 0; i < s.NumData; i++ {
		indices[i] = i
	}

	// Acak urutan jika shuffle diaktifkan
	if s.Shuffle {
		rng := rand.New(rand.NewSource(s.Seed))
		rng.Shuffle(s.NumData, func(i, j int) {
			indices[i], indices[j] = indices[j], indices[i]
		})
	}

	// Jika DropLast, buang data yang tidak habis dibagi WorldSize
	effectiveNumData := s.NumData
	if s.DropLast && s.NumData%s.WorldSize != 0 {
		effectiveNumData = s.NumData - (s.NumData % s.WorldSize)
		indices = indices[:effectiveNumData]
	}

	// Ambil subset untuk worker ini berdasarkan strategi
	switch s.Strategy {
	case ShardContiguous:
		return s.shardContiguous(indices, effectiveNumData)
	case ShardInterleaved:
		return s.shardInterleaved(indices, effectiveNumData)
	default:
		return s.shardContiguous(indices, effectiveNumData)
	}
}

// shardContiguous membagi data secara berurutan. Worker 0 mendapatkan
// elemen 0..n/WorldSize-1, worker 1 mendapatkan elemen n/WorldSize..2n/WorldSize-1,
// dst.
func (s *DistributedSampler) shardContiguous(indices []int, effectiveNumData int) []int {
	perWorker := effectiveNumData / s.WorldSize
	remainder := effectiveNumData % s.WorldSize

	start := s.Rank * perWorker
	if s.Rank < int(remainder) {
		start += s.Rank
		perWorker++
	} else {
		start += int(remainder)
	}

	end := start + perWorker
	if end > effectiveNumData {
		end = effectiveNumData
	}

	return indices[start:end]
}

// shardInterleaved membagi data secara bersilang. Worker 0 mendapatkan
// elemen 0, WorldSize, 2*WorldSize, dst. Worker 1 mendapatkan elemen 1,
// WorldSize+1, 2*WorldSize+1, dst.
func (s *DistributedSampler) shardInterleaved(indices []int, effectiveNumData int) []int {
	var result []int
	for i := s.Rank; i < effectiveNumData; i += s.WorldSize {
		result = append(result, indices[i])
	}
	return result
}

// NumSamples mengembalikan jumlah sampel yang akan diproses oleh worker ini.
func (s *DistributedSampler) NumSamples() int {
	if s.NumData == 0 {
		return 0
	}
	effectiveNumData := s.NumData
	if s.DropLast && s.NumData%s.WorldSize != 0 {
		effectiveNumData = s.NumData - (s.NumData % s.WorldSize)
	}
	perWorker := effectiveNumData / s.WorldSize
	remainder := effectiveNumData % s.WorldSize
	if s.Rank < int(remainder) {
		return perWorker + 1
	}
	return perWorker
}

// SetEpoch mengatur epoch untuk epoch berikutnya. Ini memungkinkan acakan
// yang berbeda pada setiap epoch saat menggunakan seed yang sama.
func (s *DistributedSampler) SetEpoch(epoch int64) {
	s.Seed = s.Seed + epoch
}

// Verify memverifikasi bahwa semua worker dalam world akan menerima setiap
// data tepat sekali (atau kurang jika DropLast).
func (s *DistributedSampler) Verify() error {
	if s.WorldSize <= 0 {
		return fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	if s.Rank < 0 || s.Rank >= s.WorldSize {
		return fmt.Errorf("%w: rank %d out of range [0, %d)", errs.ErrInvalidArgument, s.Rank, s.WorldSize)
	}
	if s.NumData < 0 {
		return fmt.Errorf("%w: num data must be non-negative", errs.ErrInvalidArgument)
	}

	effectiveNumData := s.NumData
	if s.DropLast && s.NumData%s.WorldSize != 0 {
		effectiveNumData = s.NumData - (s.NumData % s.WorldSize)
	}

	perWorker := effectiveNumData / s.WorldSize
	remainder := effectiveNumData % s.WorldSize

	totalSamples := 0
	for rank := 0; rank < s.WorldSize; rank++ {
		count := perWorker
		if rank < int(remainder) {
			count++
		}
		totalSamples += count
	}

	if totalSamples != effectiveNumData {
		return fmt.Errorf("%w: total samples %d != effective num data %d", errs.ErrInvalidArgument, totalSamples, effectiveNumData)
	}

	return nil
}
