package distributed

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func bughuntWorkerIdentity(id string, rank uint32) Identity {
	return Identity{RunID: "run", WorkerID: id, Rank: rank, WorldSize: 3, Epoch: 1}
}

// Regresi D2-1: Leave kedua (retry idempoten) tidak boleh menghapus
// mapping rank yang kini dimiliki worker lain; rejoin dengan rank
// yang sudah dimiliki worker live lain harus ditolak.
func TestWorkerManagerLeaveAndRejoinPreserveRankOwnership(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run", Epoch: 1, WorldSize: 3}, DefaultResourceLimits())

	if err := wm.Register(bughuntWorkerIdentity("w0", 0)); err != nil {
		t.Fatal(err)
	}
	if err := wm.Leave("w0"); err != nil {
		t.Fatal(err)
	}
	if err := wm.Register(bughuntWorkerIdentity("w2", 0)); err != nil {
		t.Fatal(err)
	}
	// Leave kedua w0 (semantik retry yang tampak idempoten).
	if err := wm.Leave("w0"); err != nil {
		t.Fatalf("second Leave(w0): %v", err)
	}
	member := wm.MemberByRank(0)
	if member == nil || member.WorkerID != "w2" {
		t.Fatalf("MemberByRank(0) after second Leave(w0) = %+v, want w2", member)
	}
	// Rank 0 masih dimiliki w2 yang live: registrasi w3 harus gagal.
	if err := wm.Register(bughuntWorkerIdentity("w3", 0)); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("Register(w3, rank0) err = %v, want rank already taken", err)
	}
	// Rejoin w0 dengan rank yang kini milik w2 harus ditolak.
	if err := wm.Register(bughuntWorkerIdentity("w0", 0)); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("rejoin Register(w0, rank0) err = %v, want rank already taken", err)
	}
	if member := wm.MemberByRank(0); member == nil || member.WorkerID != "w2" {
		t.Fatalf("MemberByRank(0) after rejected rejoin = %+v, want w2", member)
	}
}
