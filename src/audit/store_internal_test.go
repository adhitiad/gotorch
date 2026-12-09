package audit

import (
	"context"
	"errors"
	"testing"
)

func TestVerifyDetectsTamperedRecord(t *testing.T) {
	s, err := NewStore(Config{})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	for _, id := range []string{"e1", "e2", "e3"} {
		rec := sampleRecordForInternal(id)
		if _, _, err := s.Append(ctx, rec); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Verify(ctx); err != nil {
		t.Fatalf("Verify awal harus lolos: %v", err)
	}
	s.events[1].Outcome = OutcomeAllowed
	if err := s.Verify(ctx); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("Verify sesudah tamper err=%v, ingin ErrIntegrityMismatch", err)
	}
}

func TestVerifyDetectsDeletedMiddleRecord(t *testing.T) {
	s, err := NewStore(Config{})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	for _, id := range []string{"e1", "e2", "e3"} {
		if _, _, err := s.Append(ctx, sampleRecordForInternal(id)); err != nil {
			t.Fatal(err)
		}
	}
	s.events = append(s.events[:1], s.events[2:]...)
	if err := s.Verify(ctx); !errors.Is(err, ErrIntegrityMismatch) {
		t.Fatalf("Verify sesudah hapus tengah err=%v, ingin ErrIntegrityMismatch", err)
	}
}

func sampleRecordForInternal(id string) Record {
	return Record{
		EventID:  id,
		Category: CategoryQuota,
		Action:   "quota:exceeded",
		Outcome:  OutcomeDenied,
	}
}
