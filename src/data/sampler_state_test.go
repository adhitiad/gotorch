package data

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRandomSamplerStateRoundTrip(t *testing.T) {
	original, err := NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	data, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	restored, err := NewRandomSampler(12, 99)
	if err != nil {
		t.Fatalf("NewRandomSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(data); err != nil {
		t.Fatalf("UnmarshalState: %v", err)
	}
	if restored.Seed() != 7 {
		t.Fatalf("Seed restored = %d, want 7", restored.Seed())
	}
	ctx := context.Background()
	for position := int64(0); position < 12; position++ {
		want, err := original.Index(ctx, position)
		if err != nil {
			t.Fatalf("original Index(%d): %v", position, err)
		}
		got, err := restored.Index(ctx, position)
		if err != nil {
			t.Fatalf("restored Index(%d): %v", position, err)
		}
		if got != want {
			t.Fatalf("Index(%d) restored = %d, want %d", position, got, want)
		}
	}
}

func TestRandomSamplerStateRejectsMismatch(t *testing.T) {
	original, err := NewRandomSampler(12, 7)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	data, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	shorter, err := NewRandomSampler(10, 99)
	if err != nil {
		t.Fatalf("NewRandomSampler shorter: %v", err)
	}
	if err := shorter.UnmarshalState(data); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("panjang beda: %v, want ErrInvalidState", err)
	}
	if shorter.Seed() != 99 {
		t.Fatalf("Seed berubah setelah restore gagal: %d, want 99", shorter.Seed())
	}

	sequential, err := NewSequentialSampler(12)
	if err != nil {
		t.Fatalf("NewSequentialSampler: %v", err)
	}
	seqData, err := sequential.MarshalState()
	if err != nil {
		t.Fatalf("Sequential MarshalState: %v", err)
	}
	if err := shorter.UnmarshalState(seqData); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("jenis sequential ke random: %v, want ErrInvalidState", err)
	}

	corrupt := append([]byte(nil), data...)
	corrupt[0] = 'X'
	if err := shorter.UnmarshalState(corrupt); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("magic korup: %v, want ErrInvalidSerialization", err)
	}
	if err := shorter.UnmarshalState(data[:10]); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("terpotong: %v, want ErrInvalidSerialization", err)
	}
}

func TestSequentialSamplerStateRoundTrip(t *testing.T) {
	original, err := NewSequentialSampler(5)
	if err != nil {
		t.Fatalf("NewSequentialSampler: %v", err)
	}
	data, err := original.MarshalState()
	if err != nil {
		t.Fatalf("MarshalState: %v", err)
	}

	restored, err := NewSequentialSampler(5)
	if err != nil {
		t.Fatalf("NewSequentialSampler restored: %v", err)
	}
	if err := restored.UnmarshalState(data); err != nil {
		t.Fatalf("UnmarshalState: %v", err)
	}

	other, err := NewSequentialSampler(6)
	if err != nil {
		t.Fatalf("NewSequentialSampler other: %v", err)
	}
	if err := other.UnmarshalState(data); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("panjang beda: %v, want ErrInvalidState", err)
	}

	random, err := NewRandomSampler(5, 3)
	if err != nil {
		t.Fatalf("NewRandomSampler: %v", err)
	}
	randomData, err := random.MarshalState()
	if err != nil {
		t.Fatalf("Random MarshalState: %v", err)
	}
	if err := restored.UnmarshalState(randomData); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("jenis random ke sequential: %v, want ErrInvalidState", err)
	}
}
