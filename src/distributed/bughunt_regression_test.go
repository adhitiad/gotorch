package distributed

import (
	"testing"
)

// SetWorldEpoch tidak boleh menghidupkan kembali member terminal
// (Failed/Left/Terminated) menjadi Ready dan ikut membuatnya lengkap.
func TestBughuntSetWorldEpochDoesNotResurrectFailed(t *testing.T) {
	m := NewMembership(WorldID{RunID: "run-1", Epoch: 1, WorldSize: 2})
	for _, id := range []Identity{
		{RunID: "run-1", WorkerID: "w0", Rank: 0, WorldSize: 2, Epoch: 1},
		{RunID: "run-1", WorkerID: "w1", Rank: 1, WorldSize: 2, Epoch: 1},
	} {
		if _, err := m.Register(id); err != nil {
			t.Fatal(err)
		}
	}
	if !m.SetState("w1", MemberStateFailed) {
		t.Fatal("SetState Failed gagal")
	}
	m.SetWorldEpoch(2)
	if got := m.Member("w1").State; got == MemberStateReady {
		t.Fatalf("member Failed dihidupkan kembali ke Ready oleh SetWorldEpoch (state=%v)", got)
	}
	if m.IsComplete() {
		t.Fatal("IsComplete true padahal satu member Failed")
	}
}
