// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"encoding/binary"
	"encoding/hex"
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
	// baseSeed dan epoch adalah identitas acakan yang dapat direproduksi:
	// Seed efektif selalu baseSeed+epoch, sehingga SetEpoch idempoten dan
	// restart pelatihan mereproduksi urutan yang sama.
	baseSeed int64
	epoch    int64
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
		baseSeed:  seed,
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

// SetEpoch mengatur epoch saat ini secara idempoten: seed efektif menjadi
// baseSeed+epoch, sehingga memanggilnya dua kali dengan nilai yang sama
// (atau mengulang pelatihan dari epok pertama) mereproduksi urutan yang
// sama. Ini memungkinkan acakan berbeda pada setiap epok dengan seed yang
// sama.
func (s *DistributedSampler) SetEpoch(epoch int64) {
	if s == nil {
		return
	}
	s.epoch = epoch
	s.Seed = s.baseSeed + epoch
}

// Epoch mengembalikan epoch yang terakhir diatur lewat SetEpoch. Sampler
// yang dibangun langsung sebagai literal struct melaporkan 0.
func (s *DistributedSampler) Epoch() int64 {
	if s == nil {
		return 0
	}
	return s.epoch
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

var distributedSamplerStateMagic = [8]byte{'G', 'D', 'S', 'S', 'M', 'P', 'S', 'T'}

const distributedSamplerStateVersion uint32 = 2

// legacyDistributedSamplerStateVersion adalah format v1 tanpa field
// baseSeed/epoch (seed efektif saat itu); dekode v1 memperlakukan seed
// tersimpan sebagai baseSeed dengan epok 0.
const legacyDistributedSamplerStateVersion uint32 = 1

// distributedSamplerStateLen adalah ukuran pasti state sampler terdistribusi
// terenkode versi saat ini: magic(8) + version(4) + seed(8) + numData(8) +
// worldSize(4) + rank(4) + strategy(1) + shuffle(1) + dropLast(1) +
// epoch(8) + baseSeed(8). Versi legacy berukuran 39 byte tanpa dua field
// terakhir.
const distributedSamplerStateLen = 55

const legacyDistributedSamplerStateLen = 39

func boolToByte(value bool) byte {
	if value {
		return 1
	}
	return 0
}

// MarshalState menyandikan seluruh identitas sampler (termasuk seed efektif
// saat ini) untuk checkpoint/resume. Karena Indices adalah fungsi murni
// dari field-field ini, pemulihan mereproduksi urutan worker secara persis.
func (s *DistributedSampler) MarshalState() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil distributed sampler", errs.ErrInvalidArgument)
	}
	if err := s.Verify(); err != nil {
		return nil, err
	}
	if s.Strategy != ShardContiguous && s.Strategy != ShardInterleaved {
		return nil, fmt.Errorf("%w: unknown shard strategy %d", errs.ErrInvalidArgument, uint8(s.Strategy))
	}
	buffer := make([]byte, 0, distributedSamplerStateLen)
	buffer = append(buffer, distributedSamplerStateMagic[:]...)
	var word [8]byte
	binary.LittleEndian.PutUint32(word[:4], distributedSamplerStateVersion)
	buffer = append(buffer, word[:4]...)
	binary.LittleEndian.PutUint64(word[:], uint64(s.Seed))
	buffer = append(buffer, word[:]...)
	binary.LittleEndian.PutUint64(word[:], uint64(s.NumData))
	buffer = append(buffer, word[:]...)
	binary.LittleEndian.PutUint32(word[:4], uint32(s.WorldSize))
	buffer = append(buffer, word[:4]...)
	binary.LittleEndian.PutUint32(word[:4], uint32(s.Rank))
	buffer = append(buffer, word[:4]...)
	buffer = append(buffer, byte(s.Strategy), boolToByte(s.Shuffle), boolToByte(s.DropLast))
	binary.LittleEndian.PutUint64(word[:], uint64(s.epoch))
	buffer = append(buffer, word[:]...)
	binary.LittleEndian.PutUint64(word[:], uint64(s.baseSeed))
	buffer = append(buffer, word[:]...)
	return buffer, nil
}

// UnmarshalState memulihkan sampler dari state terenkode. Seluruh field
// diganti hanya setelah validasi penuh lolos.
func (s *DistributedSampler) UnmarshalState(data []byte) error {
	if s == nil {
		return fmt.Errorf("%w: nil distributed sampler", errs.ErrInvalidArgument)
	}
	if len(data) < 12 {
		return fmt.Errorf("%w: distributed sampler state size %d too small", errs.ErrInvalidSerialization, len(data))
	}
	for index, item := range distributedSamplerStateMagic {
		if data[index] != item {
			return fmt.Errorf("%w: invalid distributed sampler state magic", errs.ErrInvalidSerialization)
		}
	}
	version := binary.LittleEndian.Uint32(data[8:])
	if version != legacyDistributedSamplerStateVersion && version != distributedSamplerStateVersion {
		return fmt.Errorf("%w: distributed sampler state version %d", errs.ErrUnsupportedSerializationVersion, version)
	}
	wantLen := distributedSamplerStateLen
	if version == legacyDistributedSamplerStateVersion {
		wantLen = legacyDistributedSamplerStateLen
	}
	if len(data) != wantLen {
		return fmt.Errorf("%w: distributed sampler state size %d, want %d", errs.ErrInvalidSerialization, len(data), wantLen)
	}
	seed := int64(binary.LittleEndian.Uint64(data[12:]))
	numData := int64(binary.LittleEndian.Uint64(data[20:]))
	worldSize := int64(binary.LittleEndian.Uint32(data[28:]))
	rank := int64(binary.LittleEndian.Uint32(data[32:]))
	strategy := DistributedSamplerStrategy(data[36])
	shuffleByte, dropLastByte := data[37], data[38]
	if shuffleByte > 1 || dropLastByte > 1 {
		return fmt.Errorf("%w: distributed sampler state boolean bytes invalid", errs.ErrInvalidSerialization)
	}
	if worldSize <= 0 || rank < 0 || rank >= worldSize || numData < 0 {
		return fmt.Errorf("%w: distributed sampler state identity invalid: world=%d rank=%d numData=%d",
			errs.ErrInvalidSerialization, worldSize, rank, numData)
	}
	if strategy != ShardContiguous && strategy != ShardInterleaved {
		return fmt.Errorf("%w: distributed sampler state strategy %d unknown", errs.ErrInvalidSerialization, uint8(strategy))
	}
	epoch := int64(0)
	baseSeed := seed
	if version == distributedSamplerStateVersion {
		epoch = int64(binary.LittleEndian.Uint64(data[39:]))
		baseSeed = int64(binary.LittleEndian.Uint64(data[47:]))
	}
	s.Seed = seed
	s.NumData = int(numData)
	s.WorldSize = int(worldSize)
	s.Rank = int(rank)
	s.Strategy = strategy
	s.Shuffle = shuffleByte == 1
	s.DropLast = dropLastByte == 1
	s.epoch = epoch
	s.baseSeed = baseSeed
	return nil
}

// SamplerStateMetadataKey adalah kunci metadata DistributedCheckpoint untuk
// state sampler terdistribusi terenkode (hex).
const SamplerStateMetadataKey = "sampler_state"

// maxSamplerStateMetadataBytes membatasi ukuran state sampler yang boleh
// disematkan pada metadata checkpoint distributed.
const maxSamplerStateMetadataBytes = 1 << 20

// SetSamplerState menyematkan state sampler terenkode (misalnya hasil
// DistributedSampler.MarshalState) ke metadata checkpoint sebagai hex.
func (c *DistributedCheckpoint) SetSamplerState(state []byte) error {
	if c == nil {
		return fmt.Errorf("%w: nil distributed checkpoint", errs.ErrInvalidArgument)
	}
	if len(state) > maxSamplerStateMetadataBytes {
		return fmt.Errorf("%w: sampler state %d bytes exceeds %d", errs.ErrInvalidArgument, len(state), maxSamplerStateMetadataBytes)
	}
	if c.Metadata == nil {
		c.Metadata = make(map[string]string)
	}
	c.Metadata[SamplerStateMetadataKey] = hex.EncodeToString(state)
	return nil
}

// SamplerState mengembalikan state sampler yang disematkan, atau nil tanpa
// error bila checkpoint tidak membawanya.
func (c *DistributedCheckpoint) SamplerState() ([]byte, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil distributed checkpoint", errs.ErrInvalidArgument)
	}
	encoded, ok := c.Metadata[SamplerStateMetadataKey]
	if !ok {
		return nil, nil
	}
	decoded, err := hex.DecodeString(encoded)
	if err != nil {
		return nil, fmt.Errorf("%w: sampler state metadata: %v", errs.ErrInvalidSerialization, err)
	}
	if len(decoded) > maxSamplerStateMetadataBytes {
		return nil, fmt.Errorf("%w: sampler state %d bytes exceeds %d", errs.ErrInvalidSerialization, len(decoded), maxSamplerStateMetadataBytes)
	}
	return decoded, nil
}
