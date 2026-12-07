package data

import (
	"encoding/binary"
	"errors"
	"math/rand"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRandomSamplerEpochSemantics(t *testing.T) {
	sampler, err := NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	if sampler.Epoch() != 0 {
		t.Fatalf("Epoch awal = %d, want 0", sampler.Epoch())
	}
	epoch0 := weightedOrder(t, sampler)

	if err := sampler.SetEpoch(1); err != nil {
		t.Fatalf("SetEpoch(1): %v", err)
	}
	if sampler.Epoch() != 1 {
		t.Fatalf("Epoch = %d, want 1", sampler.Epoch())
	}
	epoch1 := weightedOrder(t, sampler)
	// Epok 1 harus sama dengan sampler baru ber-seed seed+1.
	fresh, err := NewRandomSampler(12, 8)
	if err != nil {
		t.Fatalf("NewRandomSampler fresh: %v", err)
	}
	freshOrder := weightedOrder(t, fresh)
	for i := range epoch1 {
		if epoch1[i] != freshOrder[i] {
			t.Fatalf("urutan epok 1 = %v, want sama dengan seed+1 %v", epoch1, freshOrder)
		}
	}
	// Idempoten: SetEpoch(1) lagi tidak mengubah urutan.
	if err := sampler.SetEpoch(1); err != nil {
		t.Fatalf("SetEpoch(1) kedua: %v", err)
	}
	again := weightedOrder(t, sampler)
	for i := range epoch1 {
		if again[i] != epoch1[i] {
			t.Fatalf("SetEpoch tidak idempoten: %v vs %v", again, epoch1)
		}
	}
	// Kembali ke epok 0 mereproduksi urutan awal.
	if err := sampler.SetEpoch(0); err != nil {
		t.Fatalf("SetEpoch(0): %v", err)
	}
	back := weightedOrder(t, sampler)
	for i := range epoch0 {
		if back[i] != epoch0[i] {
			t.Fatalf("kembali ke epok 0 berubah: %v vs %v", back, epoch0)
		}
	}
	var nilSampler *RandomSampler
	if err := nilSampler.SetEpoch(1); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("SetEpoch pada nil = %v, want ErrInvalidState", err)
	}
}

func TestRandomSamplerStateV2AndV1Compat(t *testing.T) {
	// State v2 (ditulis MarshalState saat ini) memulihkan epok.
	original, err := NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	if err := original.SetEpoch(3); err != nil {
		t.Fatalf("SetEpoch(3): %v", err)
	}
	state, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}
	if len(state) != samplerStateV2Len {
		t.Fatalf("ukuran state v2 = %d, want %d", len(state), samplerStateV2Len)
	}
	restored, err := NewRandomSampler(12, 99)
	if err != nil {
		t.Fatalf("NewRandomSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(state); err != nil {
		t.Fatalf("UnmarshalState v2: %v", err)
	}
	if restored.Epoch() != 3 || restored.Seed() != 7 {
		t.Fatalf("restored epoch/seed = %d/%d, want 3/7", restored.Epoch(), restored.Seed())
	}
	wantOrder := weightedOrder(t, original)
	gotOrder := weightedOrder(t, restored)
	for i := range wantOrder {
		if gotOrder[i] != wantOrder[i] {
			t.Fatalf("urutan v2 restored = %v, want %v", gotOrder, wantOrder)
		}
	}

	// State v1 lama (29 byte, tanpa epok) tetap terbaca dengan epok 0.
	v1 := make([]byte, 0, samplerStateV1Len)
	v1 = append(v1, samplerStateMagic[:]...)
	var word4 [4]byte
	binary.LittleEndian.PutUint32(word4[:], samplerStateVersion)
	v1 = append(v1, word4[:]...)
	v1 = append(v1, samplerKindRandom)
	var word [8]byte
	binary.LittleEndian.PutUint64(word[:], 12)
	v1 = append(v1, word[:]...)
	binary.LittleEndian.PutUint64(word[:], 7)
	v1 = append(v1, word[:]...)
	legacy, err := NewRandomSampler(12, 5)
	if err != nil {
		t.Fatalf("NewRandomSampler legacy: %v", err)
	}
	if err := legacy.UnmarshalState(v1); err != nil {
		t.Fatalf("UnmarshalState v1: %v", err)
	}
	if legacy.Epoch() != 0 || legacy.Seed() != 7 {
		t.Fatalf("legacy epoch/seed = %d/%d, want 0/7", legacy.Epoch(), legacy.Seed())
	}
	expected := rand.New(rand.NewSource(7)).Perm(12)
	got := weightedOrder(t, legacy)
	for i := range expected {
		if got[i] != int64(expected[i]) {
			t.Fatalf("urutan legacy = %v, want permutasi seed 7 %v", got, expected)
		}
	}
}
