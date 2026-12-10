package fleet_test

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/fleet"
)

// Release dari episode drain sebelumnya tidak boleh disajikan sebagai
// release episode baru: StartDrain baru wajib menginvalidasi record
// release lama, dan payload berbeda pada episode yang sama bukan
// replay idempoten yang valid.
func TestBughuntReleaseResourcesStaleEpisode(t *testing.T) {
	ctx := context.Background()
	coordinator, _, _ := rolloutFixture(t, drainPolicy(fleet.DrainTimeoutFailRemaining))

	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{}); err != nil {
		t.Fatal(err)
	}
	first, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1",
		[]fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}}, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	if first.KVBytes != 1<<20 {
		t.Fatalf("release pertama salah: %+v", first)
	}

	// Episode baru dengan sesi aktif: release belum boleh terjadi.
	if _, err := coordinator.StartDrain(ctx, "cluster-a", "inference", "worker-1",
		fleet.SessionLoad{Active: 2}); err != nil {
		t.Fatal(err)
	}
	if _, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1",
		[]fleet.ModelRef{{ModelID: "embed-model", Revision: "rev-b"}}, 999); !errors.Is(err, fleet.ErrResourceReleaseBlocked) {
		t.Fatalf("release episode baru dengan sesi aktif: err=%v, want ErrResourceReleaseBlocked", err)
	}

	// Sesudah cleanup episode baru terkonfirmasi, release baru dengan
	// payload barunya sendiri yang tercatat.
	if _, err := coordinator.UpdateDrainLoad(ctx, "cluster-a", "inference", "worker-1", fleet.SessionLoad{}); err != nil {
		t.Fatal(err)
	}
	second, err := coordinator.ReleaseResources(ctx, "cluster-a", "inference", "worker-1",
		[]fleet.ModelRef{{ModelID: "embed-model", Revision: "rev-b"}}, 999)
	if err != nil {
		t.Fatal(err)
	}
	if len(second.Models) != 1 || second.Models[0].ModelID != "embed-model" || second.KVBytes != 999 {
		t.Fatalf("release episode baru memakai record lama: %+v", second)
	}
}

// Replay request enrollment lama setelah revoke + re-enroll tidak boleh
// mengembalikan record episode baru seolah-olah replay idempoten dari
// request aslinya.
func TestBughuntEnrollReplayAfterRevokeAndReenroll(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)

	first, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	operator := f.issueBootstrap(t, "ops-1", "tenant-a", fleet.ActionFleetRevoke)
	if _, err := f.service.RevokeEnrollment(ctx, "cluster-a", "inference", "worker-1", operator.Secret()); err != nil {
		t.Fatal(err)
	}
	second, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-2", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	if second.Record.CredentialID == first.Record.CredentialID {
		t.Fatal("setup: re-enroll seharusnya menerbitkan credential baru")
	}

	replay, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err == nil {
		t.Fatalf("replay req-1 sesudah revoke+re-enroll diterima sebagai sukses (record=%s already=%v)",
			replay.Record.CredentialID, replay.AlreadyEnrolled)
	}
	if !errors.Is(err, fleet.ErrAlreadyEnrolled) {
		t.Fatalf("replay req-1: err=%v, want ErrAlreadyEnrolled", err)
	}
}
