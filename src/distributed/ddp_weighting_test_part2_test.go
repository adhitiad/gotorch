package distributed

import (
	"encoding/binary"
	"fmt"
	"testing"
)

func TestDistributedSamplerEpochSemanticsAndState(t *testing.T) {
	sampler, err := NewDistributedSampler(2, 0, 20, ShardContiguous, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	original := sampler.Indices()

	sampler.SetEpoch(2)
	epoch2A := sampler.Indices()
	sampler.SetEpoch(2)
	epoch2B := sampler.Indices()
	if fmt.Sprint(epoch2A) != fmt.Sprint(epoch2B) {
		t.Fatalf("SetEpoch(2) dua kali tidak idempoten: %v vs %v", epoch2A, epoch2B)
	}
	if sampler.Epoch() != 2 || sampler.Seed != 44 {
		t.Fatalf("Epoch/Seed = %d/%d, want 2/44", sampler.Epoch(), sampler.Seed)
	}
	sampler.SetEpoch(0)
	if fmt.Sprint(sampler.Indices()) != fmt.Sprint(original) {
		t.Fatal("SetEpoch(0) harus mereproduksi urutan awal persis")
	}

	// State v2 roundtrip dengan epok.
	sampler.SetEpoch(3)
	data, err := sampler.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	if len(data) != distributedSamplerStateLen {
		t.Fatalf("panjang state v2 = %d, want %d", len(data), distributedSamplerStateLen)
	}
	restored, err := NewDistributedSampler(1, 0, 1, ShardContiguous, 999, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(data); err != nil {
		t.Fatalf("UnmarshalState v2: %v", err)
	}
	if restored.Epoch() != 3 || restored.Seed != 45 {
		t.Fatalf("restored Epoch/Seed = %d/%d, want 3/45", restored.Epoch(), restored.Seed)
	}
	if fmt.Sprint(restored.Indices()) != fmt.Sprint(sampler.Indices()) {
		t.Fatal("Indices restored tidak sama dengan asal")
	}
}

func TestDistributedSamplerStateV1Compat(t *testing.T) {
	// Payload v1 manual: magic + versi 1 + seed 42 + numData 20 + world 2 +
	// rank 1 + strategy contiguous(1) + shuffle 1 + dropLast 0.
	payload := make([]byte, legacyDistributedSamplerStateLen)
	copy(payload, distributedSamplerStateMagic[:])
	binary.LittleEndian.PutUint32(payload[8:], legacyDistributedSamplerStateVersion)
	binary.LittleEndian.PutUint64(payload[12:], uint64(42))
	binary.LittleEndian.PutUint64(payload[20:], uint64(20))
	binary.LittleEndian.PutUint32(payload[28:], 2)
	binary.LittleEndian.PutUint32(payload[32:], 1)
	payload[36] = byte(ShardContiguous)
	payload[37] = 1
	payload[38] = 0

	sampler, err := NewDistributedSampler(1, 0, 1, ShardContiguous, 7, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	if err := sampler.UnmarshalState(payload); err != nil {
		t.Fatalf("UnmarshalState v1: %v", err)
	}
	if sampler.Seed != 42 || sampler.Epoch() != 0 || sampler.Rank != 1 || sampler.WorldSize != 2 || !sampler.Shuffle {
		t.Fatalf("sampler hasil v1 = seed %d epoch %d rank %d world %d shuffle %v",
			sampler.Seed, sampler.Epoch(), sampler.Rank, sampler.WorldSize, sampler.Shuffle)
	}
	sampler.SetEpoch(1)
	if sampler.Seed != 43 {
		t.Fatalf("Seed setelah SetEpoch(1) dari state v1 = %d, want 43 (baseSeed=42)", sampler.Seed)
	}
}
