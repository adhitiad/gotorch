package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/identity"
)

func fleetctlServer(t *testing.T) (*httptest.Server, string) {
	t.Helper()
	ctx := context.Background()
	clock := func() time.Time { return time.Date(2026, 12, 9, 10, 0, 0, 0, time.UTC) }
	provider, err := credential.NewStaticProvider(credential.Config{Now: clock})
	if err != nil {
		t.Fatal(err)
	}
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		t.Fatal(err)
	}
	desired := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion, ClusterID: "cluster-a", Generation: 1,
		Groups: []fleet.DesiredGroup{{
			GroupID: "inference", Replicas: 1,
			Revision: fleet.Revision{BinaryVersion: "v1.0.0", ConfigRevision: "cfg-1"},
		}},
	}
	if _, err := store.PutDesired(ctx, desired); err != nil {
		t.Fatal(err)
	}
	plane, err := fleet.NewControlPlane(fleet.ControlPlane{
		Credentials: provider, Store: store, Now: clock,
	})
	if err != nil {
		t.Fatal(err)
	}
	issued, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID: identity.TenantID("tenant-a"), SubjectID: "operator-1",
		Kind: credential.KindService, WorkerID: "operator-1",
		Actions: []authz.Action{fleet.ActionFleetInspect, fleet.ActionFleetConfigure},
		TTL:     time.Hour,
	})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(plane.Handler())
	t.Cleanup(server.Close)
	return server, issued.Secret()
}

func TestFleetctlHealthAndDesiredFlow(t *testing.T) {
	server, secret := fleetctlServer(t)
	t.Setenv("TEST_FLEET_TOKEN", secret)

	var stdout, stderr bytes.Buffer
	code := run([]string{"-server", server.URL, "-token-env", "TEST_FLEET_TOKEN", "health"}, &stdout, &stderr)
	if code != 0 || !strings.Contains(stdout.String(), `"status"`) {
		t.Fatalf("health: code=%d out=%q err=%q", code, stdout.String(), stderr.String())
	}

	stdout.Reset()
	stderr.Reset()
	code = run([]string{"-server", server.URL, "-token-env", "TEST_FLEET_TOKEN", "desired-get", "cluster-a"}, &stdout, &stderr)
	if code != 0 || !strings.Contains(stdout.String(), "cluster-a") {
		t.Fatalf("desired-get: code=%d out=%q err=%q", code, stdout.String(), stderr.String())
	}

	// desired-put dari file.
	next := map[string]any{
		"schema_version": 1, "cluster_id": "cluster-a", "generation": 2,
		"groups": []map[string]any{{
			"group_id": "inference", "replicas": 1,
			"revision": map[string]any{"binary_version": "v1.0.0", "config_revision": "cfg-2"},
		}},
	}
	raw, _ := json.Marshal(next)
	file := filepath.Join(t.TempDir(), "desired.json")
	if err := os.WriteFile(file, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"-server", server.URL, "-token-env", "TEST_FLEET_TOKEN", "desired-put", "cluster-a", file}, &stdout, &stderr)
	if code != 0 || !strings.Contains(stdout.String(), `"generation": 2`) {
		t.Fatalf("desired-put: code=%d out=%q err=%q", code, stdout.String(), stderr.String())
	}
}

func TestFleetctlTokenAndPlaintextGuards(t *testing.T) {
	server, _ := fleetctlServer(t)
	// Token env tidak ter-set: usage error code 2, bukan panic/diam.
	var stdout, stderr bytes.Buffer
	code := run([]string{"-server", server.URL, "-token-env", "TEST_FLEET_TOKEN_UNSET_XYZ", "workers", "cluster-a"}, &stdout, &stderr)
	if code != 2 {
		t.Fatalf("token hilang harus code 2, got %d (%q)", code, stderr.String())
	}
	// Token salah dari env: server 401 → CLI code 1.
	t.Setenv("TEST_FLEET_TOKEN", "token-yang-salah-panjang")
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"-server", server.URL, "-token-env", "TEST_FLEET_TOKEN", "workers", "cluster-a"}, &stdout, &stderr)
	if code != 1 || !strings.Contains(stderr.String(), "401") {
		t.Fatalf("token salah harus code 1 dengan 401: code=%d err=%q", code, stderr.String())
	}
	// Plaintext non-loopback tanpa izin eksplisit: code 2 sebelum request.
	stdout.Reset()
	stderr.Reset()
	code = run([]string{"-server", "http://203.0.113.10:8080", "-token-env", "TEST_FLEET_TOKEN", "health"}, &stdout, &stderr)
	if code != 2 || !strings.Contains(stderr.String(), "plaintext") {
		t.Fatalf("plaintext guard: code=%d err=%q", code, stderr.String())
	}
	// Perintah tak dikenal: code 2 + usage.
	code = run([]string{"-server", server.URL, "frobnicate"}, &stdout, &stderr)
	if code != 2 {
		t.Fatalf("perintah asing harus code 2, got %d", code)
	}
}

func TestFleetctlReleaseModelsArgumentParsing(t *testing.T) {
	server, secret := fleetctlServer(t)
	t.Setenv("TEST_FLEET_TOKEN", secret)
	var stdout, stderr bytes.Buffer
	// Format model tanpa '@' harus ditolak pada parse lokal (code 2),
	// bukan diabaikan diam-diam lalu memanggil server.
	code := run([]string{"-server", server.URL, "-token-env", "TEST_FLEET_TOKEN",
		"release", "cluster-a", "inference", "worker-1", "1024", "badformat"}, &stdout, &stderr)
	if code != 2 || !strings.Contains(stderr.String(), "model@revision") {
		t.Fatalf("models rusak harus code 2: code=%d err=%q", code, stderr.String())
	}
}
