package fleet_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/registry"
)

type controlFixture struct {
	server *httptest.Server
	clock  *fakeClock
	tokens map[string]string
	store  *fleet.Store
	plane  *fleet.ControlPlane
}

func (f *controlFixture) token(name string) string { return f.tokens[name] }

func setupControlFixture(t *testing.T) *controlFixture {
	t.Helper()
	ctx := context.Background()
	clock := &fakeClock{t: time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC)}
	provider, err := credential.NewStaticProvider(credential.Config{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.PutDesired(ctx, validDesired()); err != nil {
		t.Fatal(err)
	}
	enrollments, err := fleet.NewEnrollmentService(provider, store, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
		WorkerTTL:    time.Hour, Now: clock.Now,
	})
	if err != nil {
		t.Fatal(err)
	}
	manifestSource, err := fleet.NewMapManifestSource([]*registry.ModelManifest{validManifest()})
	if err != nil {
		t.Fatal(err)
	}
	deployments, err := fleet.NewDeploymentService(store, fleet.DeploymentOptions{
		Manifests: manifestSource, AllowUnsigned: true, Now: clock.Now,
	})
	if err != nil {
		t.Fatal(err)
	}
	rollout, err := fleet.NewRolloutCoordinator(fleet.RolloutPolicy{
		MaxSurge: 1, MaxUnavailable: 1,
		DrainTimeout:   5 * time.Minute,
		OnDrainTimeout: fleet.DrainTimeoutFailRemaining,
	}, fleet.RolloutOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	failures, err := fleet.NewFailureCoordinator(recoveryPolicy(), fleet.RecoveryOptions{Now: clock.Now})
	if err != nil {
		t.Fatal(err)
	}
	plane, err := fleet.NewControlPlane(fleet.ControlPlane{
		Credentials: provider, Store: store,
		Enrollments: enrollments, Deployments: deployments,
		Rollout: rollout, Failures: failures, Now: clock.Now,
	})
	if err != nil {
		t.Fatal(err)
	}
	allActions := []authz.Action{
		fleet.ActionFleetInspect, fleet.ActionFleetConfigure, fleet.ActionFleetEnroll,
		fleet.ActionFleetDeploy, fleet.ActionFleetRollback, fleet.ActionFleetDrain,
		fleet.ActionFleetRetire, fleet.ActionFleetRequalify, fleet.ActionFleetRevoke,
	}
	issue := func(subject string, actions []authz.Action) string {
		issued, err := provider.Issue(ctx, credential.IssueRequest{
			TenantID: "tenant-a", SubjectID: subject, Kind: credential.KindService,
			WorkerID: subject, Actions: actions, TTL: 24 * time.Hour,
		})
		if err != nil {
			t.Fatal(err)
		}
		return issued.Secret()
	}
	f := &controlFixture{
		clock: clock, store: store, plane: plane,
		tokens: map[string]string{
			"operator":     issue("operator-1", allActions),
			"inspect-only": issue("viewer-1", []authz.Action{fleet.ActionFleetInspect}),
			"bootstrap":    issue("worker-1", []authz.Action{fleet.ActionFleetEnroll}),
		},
	}
	f.server = httptest.NewServer(plane.Handler())
	t.Cleanup(f.server.Close)
	return f
}

func (f *controlFixture) do(t *testing.T, method, path, token string, body any) (int, []byte) {
	t.Helper()
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequest(method, f.server.URL+path, reader)
	if err != nil {
		t.Fatal(err)
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := f.server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, raw
}

func decodeMap(t *testing.T, raw []byte) map[string]any {
	t.Helper()
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("respons bukan JSON map: %v (%s)", err, raw)
	}
	return decoded
}

func TestControlHealthAndAuthGates(t *testing.T) {
	f := setupControlFixture(t)
	status, raw := f.do(t, "GET", "/fleet/v1/healthz", "", nil)
	if status != 200 || decodeMap(t, raw)["status"] != "ok" {
		t.Fatalf("healthz: %d %s", status, raw)
	}
	status, _ = f.do(t, "GET", "/fleet/v1/clusters/cluster-a/workers", "", nil)
	if status != http.StatusUnauthorized {
		t.Fatalf("tanpa token harus 401, got %d", status)
	}
	status, _ = f.do(t, "GET", "/fleet/v1/clusters/cluster-a/workers", "token-salah", nil)
	if status != http.StatusUnauthorized {
		t.Fatalf("token salah harus 401, got %d", status)
	}
	// Aksi kurang: inspect-only tidak boleh PUT desired.
	status, _ = f.do(t, "PUT", "/fleet/v1/clusters/cluster-a/desired", f.token("inspect-only"), validDesired())
	if status != http.StatusForbidden {
		t.Fatalf("aksi kurang harus 403, got %d", status)
	}
}

func TestControlRotatedOutTokenRejected(t *testing.T) {
	ctx := context.Background()
	f := setupControlFixture(t)
	// Rotasi secret operator: token lama (ViaPreviousSecret) ditolak.
	provider := f.plane.Credentials
	records := provider.(interface {
		Records() []credential.Credential
	}).Records()
	var operatorID string
	for _, record := range records {
		if record.SubjectID == "operator-1" {
			operatorID = record.ID
		}
	}
	manager := provider.(credential.Manager)
	if _, err := manager.Rotate(ctx, operatorID); err != nil {
		t.Fatal(err)
	}
	status, _ := f.do(t, "GET", "/fleet/v1/clusters/cluster-a/workers", f.token("operator"), nil)
	if status != http.StatusUnauthorized {
		t.Fatalf("token hasil rotasi harus 401, got %d", status)
	}
}

func TestControlDesiredConfigureFencing(t *testing.T) {
	f := setupControlFixture(t)
	status, raw := f.do(t, "GET", "/fleet/v1/clusters/cluster-a/desired", f.token("operator"), nil)
	if status != 200 || decodeMap(t, raw)["cluster_id"] != "cluster-a" {
		t.Fatalf("get desired: %d %s", status, raw)
	}
	next := validDesired()
	next.Generation = 4
	status, raw = f.do(t, "PUT", "/fleet/v1/clusters/cluster-a/desired", f.token("operator"), next)
	if status != 200 || decodeMap(t, raw)["generation"] != float64(4) {
		t.Fatalf("put desired: %d %s", status, raw)
	}
	status, _ = f.do(t, "PUT", "/fleet/v1/clusters/cluster-a/desired", f.token("operator"), validDesired())
	if status != http.StatusConflict {
		t.Fatalf("put generation basi harus 409, got %d", status)
	}
	mismatch := validDesired()
	mismatch.ClusterID = "cluster-b"
	mismatch.Generation = 9
	status, _ = f.do(t, "PUT", "/fleet/v1/clusters/cluster-a/desired", f.token("operator"), mismatch)
	if status != http.StatusBadRequest {
		t.Fatalf("cluster mismatch path/body harus 400, got %d", status)
	}
}

func enrollWorkerViaAPI(t *testing.T, f *controlFixture) map[string]any {
	t.Helper()
	body := map[string]any{
		"request_id":       "req-1",
		"config":           validBootstrapConfig(),
		"bootstrap_secret": f.token("bootstrap"),
	}
	status, raw := f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1/enroll", f.token("operator"), body)
	if status != 200 {
		t.Fatalf("enroll: %d %s", status, raw)
	}
	return decodeMap(t, raw)
}

func TestControlEnrollAndInspectWorkers(t *testing.T) {
	f := setupControlFixture(t)
	result := enrollWorkerViaAPI(t, f)
	if result["already_enrolled"] != false || result["worker_secret"] == "" || result["worker_secret"] == nil {
		t.Fatalf("enroll response salah: %v", result)
	}
	// Replay: tanpa secret baru.
	body := map[string]any{
		"request_id": "req-1", "config": validBootstrapConfig(),
		"bootstrap_secret": f.token("bootstrap"),
	}
	status, raw := f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1/enroll", f.token("operator"), body)
	if status != 200 {
		t.Fatalf("replay enroll: %d %s", status, raw)
	}
	replay := decodeMap(t, raw)
	if replay["already_enrolled"] != true || replay["worker_secret"] != nil {
		t.Fatalf("replay harus tanpa secret: %v", replay)
	}
	// Path/body mismatch.
	bad := map[string]any{
		"request_id": "req-2", "config": validBootstrapConfig(),
		"bootstrap_secret": f.token("bootstrap"),
	}
	status, _ = f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-2/enroll", f.token("operator"), bad)
	if status != http.StatusBadRequest {
		t.Fatalf("path mismatch harus 400, got %d", status)
	}
	// Inspect list + single.
	status, raw = f.do(t, "GET", "/fleet/v1/clusters/cluster-a/workers", f.token("operator"), nil)
	if status != 200 {
		t.Fatalf("list workers: %d", status)
	}
	var views []map[string]any
	if err := json.Unmarshal(raw, &views); err != nil || len(views) != 1 {
		t.Fatalf("views: %v %s", err, raw)
	}
	if views[0]["quarantined"] != false {
		t.Fatalf("worker baru tidak boleh quarantined: %v", views[0])
	}
	status, _ = f.do(t, "GET", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-x", f.token("operator"), nil)
	if status != http.StatusNotFound {
		t.Fatalf("worker tak dikenal harus 404, got %d", status)
	}
}

func TestControlDeployDrainReleaseRetireFlow(t *testing.T) {
	f := setupControlFixture(t)
	_ = enrollWorkerViaAPI(t, f)
	now := f.clock.Now()

	manifest := validDeploymentManifest()
	status, raw := f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/deployments", f.token("operator"), map[string]any{
		"manifest": manifest,
		"reports":  []fleet.CapabilityReport{validReport(now)},
	})
	if status != 200 {
		t.Fatalf("apply deployment: %d %s", status, raw)
	}
	if decodeMap(t, raw)["generation"] != float64(4) {
		t.Fatalf("record deployment salah: %s", raw)
	}
	status, raw = f.do(t, "GET", "/fleet/v1/clusters/cluster-a/groups/inference/deployment", f.token("operator"), nil)
	if status != 200 || decodeMap(t, raw)["state"] != "pending" {
		t.Fatalf("deployment harus pending awal: %d %s", status, raw)
	}
	// Rollback tanpa known-good: 409.
	status, _ = f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/deployment/rollback", f.token("operator"), nil)
	if status != http.StatusConflict {
		t.Fatalf("rollback tanpa known-good harus 409, got %d", status)
	}

	base := "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1"
	status, raw = f.do(t, "POST", base+"/drain", f.token("operator"), map[string]any{"active_sessions": 2, "streaming": 0})
	if status != 200 {
		t.Fatalf("drain: %d %s", status, raw)
	}
	// Retire sebelum drain selesai: 409.
	status, _ = f.do(t, "POST", base+"/retire", f.token("operator"), nil)
	if status != http.StatusConflict {
		t.Fatalf("retire sebelum drain selesai harus 409, got %d", status)
	}
	// Release sebelum cleanup: 409.
	status, _ = f.do(t, "POST", base+"/release", f.token("operator"), map[string]any{"kv_bytes": 10})
	if status != http.StatusConflict {
		t.Fatalf("release sebelum cleanup harus 409, got %d", status)
	}
	status, raw = f.do(t, "POST", base+"/drain-progress", f.token("operator"), map[string]any{"active_sessions": 0, "streaming": 0})
	if status != 200 || decodeMap(t, raw)["state"] != "completed" {
		t.Fatalf("drain-progress: %d %s", status, raw)
	}
	status, raw = f.do(t, "POST", base+"/release", f.token("operator"), map[string]any{
		"models": []fleet.ModelRef{{ModelID: "chat-model", Revision: "rev-a"}}, "kv_bytes": 1024,
	})
	if status != 200 {
		t.Fatalf("release: %d %s", status, raw)
	}
	status, raw = f.do(t, "POST", base+"/retire", f.token("operator"), nil)
	if status != 200 || decodeMap(t, raw)["revoked"] != true {
		t.Fatalf("retire: %d %s", status, raw)
	}
}

func TestControlQuarantineInspectAndRequalify(t *testing.T) {
	ctx := context.Background()
	f := setupControlFixture(t)
	_ = enrollWorkerViaAPI(t, f)
	for i := 0; i < 3; i++ {
		if _, err := f.plane.Failures.RecordAssessment(ctx, crashAssessment(f.clock.Now())); err != nil {
			t.Fatal(err)
		}
	}
	status, raw := f.do(t, "GET", "/fleet/v1/clusters/cluster-a/groups/inference/quarantine", f.token("operator"), nil)
	if status != 200 {
		t.Fatalf("quarantine list: %d %s", status, raw)
	}
	var records []map[string]any
	if err := json.Unmarshal(raw, &records); err != nil || len(records) != 1 {
		t.Fatalf("quarantine records: %v %s", err, raw)
	}
	status, raw = f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1/requalify", f.token("operator"), map[string]any{
		"healthy_streak": 2, "latest_kind": "none",
		"latest_assessed_at": f.clock.Now().Format("2006-01-02T15:04:05Z"),
	})
	if status != 200 {
		t.Fatalf("requalify policy: %d %s", status, raw)
	}
	status, raw = f.do(t, "GET", "/fleet/v1/clusters/cluster-a/groups/inference/quarantine", f.token("operator"), nil)
	if status != 200 {
		t.Fatalf("quarantine sesudah requalify: %d %s", status, raw)
	}
	if err := json.Unmarshal(raw, &records); err != nil || len(records) != 0 {
		t.Fatalf("quarantine sesudah requalify harus kosong: %s", raw)
	}

	status, raw = f.do(t, "GET", "/fleet/v1/diagnostics", f.token("operator"), nil)
	if status != 200 {
		t.Fatalf("diagnostics: %d", status)
	}
	diag := decodeMap(t, raw)
	if diag["enrollments"] != float64(1) || diag["quarantined_active"] != float64(0) {
		t.Fatalf("diagnostics salah: %v", diag)
	}
}

func TestControlMalformedBodiesFailClosed(t *testing.T) {
	f := setupControlFixture(t)
	// JSON rusak.
	req, _ := http.NewRequest("POST", f.server.URL+"/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1/enroll", bytes.NewReader([]byte("{bukan json")))
	req.Header.Set("Authorization", "Bearer "+f.token("operator"))
	resp, err := f.server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("JSON rusak harus 400, got %d", resp.StatusCode)
	}
	// Field tak dikenal.
	status, _ := f.do(t, "POST", "/fleet/v1/clusters/cluster-a/groups/inference/instances/worker-1/drain", f.token("operator"), map[string]any{
		"active_sessions": 0, "streaming": 0, "shell_command": "rm -rf /",
	})
	if status != http.StatusBadRequest {
		t.Fatalf("field asing (termasuk shell) harus 400, got %d", status)
	}
}
