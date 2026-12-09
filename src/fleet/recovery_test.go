package fleet_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/fleet"
)

func assessmentOf(kind fleet.FailureKind, at time.Time) fleet.FailureAssessment {
	assessment := crashAssessment(at)
	assessment.Kind = kind
	return assessment
}

func TestBeginRecoveryBudgetIdempotencyAndCompletion(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, audit := recoveryFixture(t)
	now := clock.Now()
	crash := assessmentOf(fleet.FailureCrash, now)

	permit, err := coordinator.BeginRecovery(ctx, crash, "op-1", testDigest('a'), "")
	if err != nil {
		t.Fatal(err)
	}
	if permit.Attempt != 1 || permit.Backoff != time.Second || permit.OperationID != "op-1" || permit.Completed {
		t.Fatalf("permit pertama salah: %+v", permit)
	}
	// Acquire ulang jaringan untuk operationID sama: permit sama, tanpa charge budget baru.
	again, err := coordinator.BeginRecovery(ctx, crash, "op-1", testDigest('a'), "")
	if err != nil {
		t.Fatal(err)
	}
	if again.Attempt != 1 || again.IdempotencyKey != permit.IdempotencyKey {
		t.Fatalf("replay acquire harus permit sama: %+v vs %+v", again, permit)
	}
	// operationID sama payload berbeda: konflik.
	if _, err := coordinator.BeginRecovery(ctx, crash, "op-1", testDigest('b'), ""); !errors.Is(err, fleet.ErrOperationConflict) {
		t.Fatalf("payload konflik: err = %v", err)
	}

	completed, err := coordinator.CompleteRecovery(ctx, "op-1", testDigest('c'))
	if err != nil {
		t.Fatal(err)
	}
	if !completed.Completed {
		t.Fatalf("permit selesai salah: %+v", completed)
	}
	// Replay begin sesudah complete mengembalikan permit completed tanpa eksekusi baru.
	replayed, err := coordinator.BeginRecovery(ctx, crash, "op-1", testDigest('a'), "")
	if err != nil {
		t.Fatal(err)
	}
	if !replayed.Completed || replayed.Attempt != 1 {
		t.Fatalf("replay sesudah complete: %+v", replayed)
	}
	// Complete ulang hasil sama idempoten; hasil berbeda konflik.
	if _, err := coordinator.CompleteRecovery(ctx, "op-1", testDigest('c')); err != nil {
		t.Fatal(err)
	}
	if _, err := coordinator.CompleteRecovery(ctx, "op-1", testDigest('d')); !errors.Is(err, fleet.ErrOperationConflict) {
		t.Fatalf("complete hasil berbeda: err = %v", err)
	}
	if !audit.has("fleet.recovery.begin", "ok") || !audit.has("fleet.recovery.complete", "ok") {
		t.Fatal("audit recovery tidak lengkap")
	}
}

func TestRetryBudgetExhaustionAndWindowReset(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := recoveryFixture(t)
	now := clock.Now()
	crash := assessmentOf(fleet.FailureCrash, now)
	digests := []byte{'a', 'b', 'c'}
	wantBackoff := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}
	for i, marker := range digests {
		permit, err := coordinator.BeginRecovery(ctx, crash, "op-"+string(rune('1'+i)), testDigest(marker), "")
		if err != nil {
			t.Fatal(err)
		}
		if permit.Attempt != i+1 || permit.Backoff != wantBackoff[i] {
			t.Fatalf("attempt %d salah: %+v", i+1, permit)
		}
	}
	if _, err := coordinator.BeginRecovery(ctx, crash, "op-4", testDigest('d'), ""); !errors.Is(err, fleet.ErrRetryBudgetExhausted) {
		t.Fatalf("budget habis: err = %v", err)
	}
	// Jendela geser 10 menit: sesudahnya budget terisi kembali.
	// Assessment wajib segar pada jam sekarang (bukan assessment lama).
	clock.Advance(11 * time.Minute)
	freshCrash := assessmentOf(fleet.FailureCrash, clock.Now())
	permit, err := coordinator.BeginRecovery(ctx, freshCrash, "op-5", testDigest('d'), "")
	if err != nil {
		t.Fatal(err)
	}
	if permit.Attempt != 1 {
		t.Fatalf("sesudah jendela attempt harus reset ke 1: %+v", permit)
	}
}

func TestBeginRecoveryKindGates(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := recoveryFixture(t)
	now := clock.Now()
	cases := map[string]fleet.FailureKind{
		"partition":     fleet.FailurePartition,
		"slow":          fleet.FailureSlow,
		"none":          fleet.FailureNone,
		"indeterminate": fleet.FailureIndeterminate,
	}
	i := 0
	for name, kind := range cases {
		t.Run(name, func(t *testing.T) {
			i++
			_, err := coordinator.BeginRecovery(ctx, assessmentOf(kind, now), "op-gate", testDigest(byte('a'+i)), "")
			if !errors.Is(err, fleet.ErrRecoveryDenied) {
				t.Fatalf("kind %q harus ditolak recovery: err = %v", kind, err)
			}
		})
	}
	// unhealthy_model diizinkan seperti crash.
	if _, err := coordinator.BeginRecovery(ctx, assessmentOf(fleet.FailureUnhealthyModel, now), "op-unhealthy", testDigest('e'), ""); err != nil {
		t.Fatalf("unhealthy_model harus boleh recovery: %v", err)
	}
}

func TestBeginRecoveryBlockedWhileQuarantined(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := recoveryFixture(t)
	now := clock.Now()
	for i := 0; i < 3; i++ {
		if _, err := coordinator.RecordAssessment(ctx, crashAssessment(now)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := coordinator.BeginRecovery(ctx, assessmentOf(fleet.FailureCrash, now), "op-q", testDigest('a'), ""); !errors.Is(err, fleet.ErrRecoveryDenied) {
		t.Fatalf("recovery saat karantina harus ditolak: err = %v", err)
	}
}

func TestOperationLedgerBoundedEviction(t *testing.T) {
	ctx := context.Background()
	policy := recoveryPolicy()
	policy.MaxOperations = 2
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	coordinator, err := fleet.NewFailureCoordinator(policy, fleet.RecoveryOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	begin := func(id string, marker byte) error {
		_, err := coordinator.BeginOperation(ctx, "cluster-a", "inference", "worker-1", id, "resume_workflow", testDigest(marker))
		return err
	}
	if err := begin("op-a", 'a'); err != nil {
		t.Fatal(err)
	}
	if err := begin("op-b", 'b'); err != nil {
		t.Fatal(err)
	}
	// Penuh oleh in-progress: gagal tertutup, tidak mengeviksi yang belum selesai.
	if err := begin("op-c", 'c'); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("ledger penuh in-progress: err = %v", err)
	}
	// Selesaikan op-a: kini op-c boleh masuk mengeviksinya.
	if _, err := coordinator.CompleteOperation(ctx, "op-a", testDigest('d')); err != nil {
		t.Fatal(err)
	}
	if err := begin("op-c", 'c'); err != nil {
		t.Fatal(err)
	}
	// op-a sudah terusik: begin ulang adalah operasi baru (jendela dedup terbatas, terdokumentasi).
	if _, err := coordinator.CompleteOperation(ctx, "op-b", testDigest('d')); err != nil {
		t.Fatal(err)
	}
	permit, err := coordinator.BeginOperation(ctx, "cluster-a", "inference", "worker-1", "op-a", "resume_workflow", testDigest('a'))
	if err != nil {
		t.Fatal(err)
	}
	if permit.Duplicate {
		t.Fatal("op-a yang terusik tidak boleh lagi duplicate")
	}
	// Complete unknown.
	if _, err := coordinator.CompleteOperation(ctx, "op-zzz", testDigest('a')); !errors.Is(err, fleet.ErrOperationNotFound) {
		t.Fatalf("complete tak dikenal: err = %v", err)
	}
}

func TestCheckpointsSafeGatingAndRecoveryResume(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := recoveryFixture(t)
	now := clock.Now()

	unsafe := fleet.RecoveryCheckpoint{
		SchemaVersion: fleet.SchemaVersion, CheckpointID: "cp-unsafe",
		ClusterID: "cluster-a", GroupID: "inference", InstanceID: "worker-1",
		Kind: fleet.CheckpointSessionState, Generation: 5,
		Revision: newRevision(), CreatedAt: now,
		ActiveSessions: 2, Persisted: true, ResumeSafe: true, // input berbohong; fleet menghitung ulang
	}
	stored, err := coordinator.RecordCheckpoint(ctx, unsafe)
	if err != nil {
		t.Fatal(err)
	}
	if stored.ResumeSafe {
		t.Fatal("checkpoint dengan sesi aktif tidak boleh resume-safe walau input mengklaim true")
	}
	if _, err := coordinator.ResumeCheckpoint(ctx, "cp-unsafe"); !errors.Is(err, fleet.ErrCheckpointNotSafe) {
		t.Fatalf("resume unsafe: err = %v", err)
	}
	if _, ok := coordinator.LatestSafeCheckpoint("cluster-a", "inference", "worker-1"); ok {
		t.Fatal("latest safe tidak boleh ada dari checkpoint unsafe")
	}

	safe := unsafe
	safe.CheckpointID = "cp-safe"
	safe.ActiveSessions = 0
	safe.ResumeSafe = false // input false; fleet menghitung dari Persisted+sesi
	stored, err = coordinator.RecordCheckpoint(ctx, safe)
	if err != nil {
		t.Fatal(err)
	}
	if !stored.ResumeSafe {
		t.Fatal("checkpoint persisted tanpa sesi harus resume-safe")
	}
	latest, ok := coordinator.LatestSafeCheckpoint("cluster-a", "inference", "worker-1")
	if !ok || latest.CheckpointID != "cp-safe" {
		t.Fatalf("latest safe salah: %+v %v", latest, ok)
	}
	resumed, err := coordinator.ResumeCheckpoint(ctx, "cp-safe")
	if err != nil || resumed.CheckpointID != "cp-safe" {
		t.Fatalf("resume safe: %+v %v", resumed, err)
	}
	// Idempoten isi sama; konflik isi berbeda.
	if _, err := coordinator.RecordCheckpoint(ctx, safe); err != nil {
		t.Fatal(err)
	}
	changed := safe
	changed.Generation = 6
	if _, err := coordinator.RecordCheckpoint(ctx, changed); !errors.Is(err, fleet.ErrCheckpointConflict) {
		t.Fatalf("checkpoint konflik: err = %v", err)
	}
	if _, err := coordinator.ResumeCheckpoint(ctx, "cp-zzz"); !errors.Is(err, fleet.ErrCheckpointNotFound) {
		t.Fatalf("resume tak dikenal: err = %v", err)
	}

	// BeginRecovery dengan checkpoint unsafe ditolak; dengan yang safe lolos.
	crash := assessmentOf(fleet.FailureCrash, now)
	if _, err := coordinator.BeginRecovery(ctx, crash, "op-cp1", testDigest('a'), "cp-unsafe"); !errors.Is(err, fleet.ErrCheckpointNotSafe) {
		t.Fatalf("recovery dengan checkpoint unsafe: err = %v", err)
	}
	permit, err := coordinator.BeginRecovery(ctx, crash, "op-cp2", testDigest('a'), "cp-safe")
	if err != nil {
		t.Fatal(err)
	}
	if permit.CheckpointID != "cp-safe" {
		t.Fatalf("permit harus membawa checkpoint: %+v", permit)
	}
}

func TestBeginRecoveryRejectsStaleAssessment(t *testing.T) {
	ctx := context.Background()
	coordinator, clock, _ := recoveryFixture(t)
	crashAtStart := assessmentOf(fleet.FailureCrash, clock.Now())
	// Assessment basi: dibuat jauh sebelum heartbeat timeout policy (30s).
	clock.Advance(10 * time.Minute)
	if _, err := coordinator.BeginRecovery(ctx, crashAtStart, "op-stale", testDigest('a'), ""); !errors.Is(err, fleet.ErrRecoveryDenied) {
		t.Fatalf("assessment basi harus ditolak: err = %v", err)
	}
	// Assessment dari masa depan di luar skew juga ditolak.
	future := assessmentOf(fleet.FailureCrash, clock.Now().Add(10*time.Minute))
	if _, err := coordinator.BeginRecovery(ctx, future, "op-future", testDigest('a'), ""); !errors.Is(err, fleet.ErrRecoveryDenied) {
		t.Fatalf("assessment masa depan harus ditolak: err = %v", err)
	}
	// Assessment segar pada jam sekarang tetap lolos.
	fresh := assessmentOf(fleet.FailureCrash, clock.Now())
	if _, err := coordinator.BeginRecovery(ctx, fresh, "op-fresh", testDigest('a'), ""); err != nil {
		t.Fatalf("assessment segar harus lolos: %v", err)
	}
}

func TestBeginRecoveryLedgerFullDoesNotBurnBudget(t *testing.T) {
	ctx := context.Background()
	policy := recoveryPolicy()
	policy.MaxOperations = 1
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	coordinator, err := fleet.NewFailureCoordinator(policy, fleet.RecoveryOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := coordinator.BeginOperation(ctx, "cluster-a", "inference", "worker-1", "op-a", "resume_workflow", testDigest('a')); err != nil {
		t.Fatal(err)
	}
	crash := assessmentOf(fleet.FailureCrash, clock.Now())
	if _, err := coordinator.BeginRecovery(ctx, crash, "op-r", testDigest('b'), ""); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("ledger penuh in-progress: err = %v", err)
	}
	if _, err := coordinator.CompleteOperation(ctx, "op-a", testDigest('c')); err != nil {
		t.Fatal(err)
	}
	permit, err := coordinator.BeginRecovery(ctx, crash, "op-r2", testDigest('b'), "")
	if err != nil {
		t.Fatal(err)
	}
	if permit.Attempt != 1 {
		t.Fatalf("attempt gagal-ledger tidak boleh membakar budget: attempt = %d", permit.Attempt)
	}
}
