package fleet_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
)

func TestEnrollIdempotencyDuplicatesAndConflicts(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)
	other := f.issueBootstrap(t, "worker-2", "tenant-a", fleet.ActionFleetEnroll)

	first, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	// Replay persis: idempoten, tanpa secret baru.
	replay, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatalf("replay idempoten ditolak: %v", err)
	}
	if !replay.AlreadyEnrolled || replay.Issued.Secret() != "" || replay.Record.CredentialID != first.Record.CredentialID {
		t.Fatalf("replay salah: %+v", replay)
	}
	if got := f.service.EnrollmentCount(); got != 1 {
		t.Fatalf("count setelah replay = %d", got)
	}
	// requestID sama, isi berbeda: konflik.
	otherConfig := validBootstrapConfig()
	otherConfig.InstanceID = "worker-2"
	if _, err := f.service.Enroll(ctx, otherConfig, "req-1", other.Secret()); !errors.Is(err, fleet.ErrRequestConflict) {
		t.Fatalf("requestID konflik: err = %v", err)
	}
	// Request baru untuk instance yang sama: duplikat.
	if _, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-2", bootstrap.Secret()); !errors.Is(err, fleet.ErrAlreadyEnrolled) {
		t.Fatalf("duplikat enrollment: err = %v", err)
	}
}

func TestEnrollConcurrentDuplicateOnlyOnce(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)
	var wg sync.WaitGroup
	results := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, err := f.service.Enroll(ctx, validBootstrapConfig(), fmt.Sprintf("req-%d", i), bootstrap.Secret())
			results <- err
		}(i)
	}
	wg.Wait()
	close(results)
	successes, duplicates := 0, 0
	for err := range results {
		switch {
		case err == nil:
			successes++
		case errors.Is(err, fleet.ErrAlreadyEnrolled):
			duplicates++
		default:
			t.Fatalf("error tak terduga pada enroll konkuren: %v", err)
		}
	}
	if successes != 1 || duplicates != 7 {
		t.Fatalf("successes = %d, duplicates = %d; ingin 1 dan 7", successes, duplicates)
	}
	if got := f.service.EnrollmentCount(); got != 1 {
		t.Fatalf("EnrollmentCount = %d, ingin 1", got)
	}
}

func TestRotateWorkerCredentialRejectsOldSecret(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)
	enrolled, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	oldSecret := enrolled.Issued.Secret()
	rotated, err := f.service.RotateWorkerCredential(ctx, oldSecret)
	if err != nil {
		t.Fatal(err)
	}
	if rotated.Secret() == "" || rotated.Secret() == oldSecret {
		t.Fatal("rotasi wajib mengeluarkan secret baru berbeda")
	}
	if _, err := f.service.AuthenticateWorker(ctx, rotated.Secret()); err != nil {
		t.Fatalf("secret baru ditolak: %v", err)
	}
	if _, err := f.service.AuthenticateWorker(ctx, oldSecret); !errors.Is(err, fleet.ErrEnrollmentDenied) {
		t.Fatalf("secret lama sesudah rotasi harus ditolak: %v", err)
	}
	if !f.audit.has("fleet.rotate", "ok") {
		t.Fatal("audit rotate ok tidak terekam")
	}
	if _, err := f.service.RotateWorkerCredential(ctx, "secret-salah-yang-panjang"); err == nil {
		t.Fatal("rotasi dengan secret salah harus gagal")
	}
}

func TestRevokeEnrollmentAndReenrollAfterRevoke(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)
	enrolled, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	workerSecret := enrolled.Issued.Secret()

	// Secret worker sendiri tidak cukup untuk revoke.
	if _, err := f.service.RevokeEnrollment(ctx, "cluster-a", "inference", "worker-1", workerSecret); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("revoke oleh worker: err = %v", err)
	}
	operator := f.issueBootstrap(t, "ops-1", "tenant-a", fleet.ActionFleetRevoke)
	revoked, err := f.service.RevokeEnrollment(ctx, "cluster-a", "inference", "worker-1", operator.Secret())
	if err != nil {
		t.Fatal(err)
	}
	if !revoked.Revoked {
		t.Fatalf("record hasil revoke tidak revoked: %+v", revoked)
	}
	if _, err := f.service.AuthenticateWorker(ctx, workerSecret); err == nil {
		t.Fatal("secret worker yang dicabut masih dapat diautentikasi")
	}
	// Idempoten.
	again, err := f.service.RevokeEnrollment(ctx, "cluster-a", "inference", "worker-1", operator.Secret())
	if err != nil || !again.Revoked {
		t.Fatalf("revoke kedua: record = %+v err = %v", again, err)
	}
	if !f.audit.has("fleet.revoke", "ok") {
		t.Fatal("audit revoke ok tidak terekam")
	}
	// Enrollment ulang sesudah revoke dibuka dengan request baru.
	reenrolled, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-2", bootstrap.Secret())
	if err != nil {
		t.Fatalf("re-enroll sesudah revoke ditolak: %v", err)
	}
	if reenrolled.Record.Revoked || reenrolled.Issued.Secret() == workerSecret {
		t.Fatal("re-enroll harus mengeluarkan credential aktif baru")
	}
	if _, err := f.service.AuthenticateWorker(ctx, reenrolled.Issued.Secret()); err != nil {
		t.Fatal(err)
	}
}

func TestExpiredWorkerCredentialAllowsReenroll(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	bootstrap := f.issueBootstrap(t, "worker-1", "tenant-a", fleet.ActionFleetEnroll)
	enrolled, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-1", bootstrap.Secret())
	if err != nil {
		t.Fatal(err)
	}
	f.clock.Advance(2 * time.Hour) // WorkerTTL fixture 1 jam; bootstrap 24 jam masih valid
	if _, err := f.service.AuthenticateWorker(ctx, enrolled.Issued.Secret()); !errors.Is(err, credential.ErrCredentialExpired) {
		t.Fatalf("auth sesudah kedaluwarsa: err = %v", err)
	}
	if _, err := f.service.RotateWorkerCredential(ctx, enrolled.Issued.Secret()); err == nil {
		t.Fatal("rotasi credential kedaluwarsa harus gagal")
	}
	reenrolled, err := f.service.Enroll(ctx, validBootstrapConfig(), "req-2", bootstrap.Secret())
	if err != nil {
		t.Fatalf("re-enroll sesudah kedaluwarsa ditolak: %v", err)
	}
	if got := f.service.EnrollmentCount(); got != 1 {
		t.Fatalf("record kedaluwarsa harus tergantikan, count = %d", got)
	}
	if _, err := f.service.AuthenticateWorker(ctx, reenrolled.Issued.Secret()); err != nil {
		t.Fatal(err)
	}
}

func TestAuthenticateWorkerRejectsUnenrolledCredential(t *testing.T) {
	ctx := context.Background()
	f := newEnrollmentFixture(t)
	// Credential provider valid, tetapi tidak pernah enrolled ke fleet.
	stray := f.issueBootstrap(t, "worker-9", "tenant-a", fleet.ActionFleetReport)
	if _, err := f.service.AuthenticateWorker(ctx, stray.Secret()); !errors.Is(err, fleet.ErrEnrollmentDenied) {
		t.Fatalf("credential tak ter-enroll: err = %v", err)
	}
}
