package fleet_test

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/fleet"
	"github.com/adhitiad/gotorch/src/identity"
)

// runQualificationChild adalah mode anak proses-terpisah untuk
// TestQualificationSeparateProcessFlow: server control-plane sungguhan
// di loopback dengan desired 1 replica dan deployment unsigned lokal.
// Token dicetak ke stdout hanya untuk proses induk pengujian lokal;
// ini bukti loopback multi-proses, BUKAN bukti multi-host.
func runQualificationChild() int {
	ctx := context.Background()
	provider, err := credential.NewStaticProvider(credential.Config{})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	desired := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion, ClusterID: "cluster-a", Generation: 1,
		Groups: []fleet.DesiredGroup{{
			GroupID: "inference", Replicas: 1,
			Revision: fleet.Revision{BinaryVersion: "v1.0.0", ConfigRevision: "cfg-1"},
		}},
	}
	if _, err := store.PutDesired(ctx, desired); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	enrollments, err := fleet.NewEnrollmentService(provider, store, fleet.EnrollmentOptions{
		TrustDomains: map[string]identity.TenantID{"prod.example": "tenant-a"},
		WorkerTTL:    time.Hour,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	deployments, err := fleet.NewDeploymentService(store, fleet.DeploymentOptions{AllowUnsigned: true})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	rollout, err := fleet.NewRolloutCoordinator(fleet.RolloutPolicy{
		MaxSurge: 1, MaxUnavailable: 1,
		DrainTimeout:   5 * time.Minute,
		OnDrainTimeout: fleet.DrainTimeoutFailRemaining,
	}, fleet.RolloutOptions{})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	failures, err := fleet.NewFailureCoordinator(recoveryPolicy(), fleet.RecoveryOptions{})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	plane, err := fleet.NewControlPlane(fleet.ControlPlane{
		Credentials: provider, Store: store,
		Enrollments: enrollments, Deployments: deployments,
		Rollout: rollout, Failures: failures,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	issue := func(subject string, actions []authz.Action) string {
		issued, err := provider.Issue(ctx, credential.IssueRequest{
			TenantID: "tenant-a", SubjectID: subject, Kind: credential.KindService,
			WorkerID: subject, Actions: actions, TTL: 24 * time.Hour,
		})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return issued.Secret()
	}
	bootstrap := issue("worker-1", []authz.Action{fleet.ActionFleetEnroll})
	operator := issue("operator-1", []authz.Action{
		fleet.ActionFleetInspect, fleet.ActionFleetConfigure, fleet.ActionFleetEnroll,
		fleet.ActionFleetDeploy, fleet.ActionFleetRollback, fleet.ActionFleetDrain,
		fleet.ActionFleetRetire, fleet.ActionFleetRequalify, fleet.ActionFleetRevoke,
	})
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Fprintf(os.Stdout, "ADDR %s\nBOOTSTRAP %s\nOPERATOR %s\n", listener.Addr().String(), bootstrap, operator)
	if err := http.Serve(listener, plane.Handler()); err != nil {
		fmt.Fprintln(os.Stderr, "serve:", err)
		return 1
	}
	return 0
}

type qualChild struct {
	cmd       *exec.Cmd
	addr      string
	bootstrap string
	operator  string
}

func startQualificationChild(t *testing.T) *qualChild {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	cmd.Env = append(os.Environ(), "FLEET_QUAL_CHILD=1")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	child := &qualChild{cmd: cmd}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	lines := make(chan string, 3)
	go func() {
		scanner := bufio.NewScanner(stdout)
		for scanner.Scan() {
			lines <- scanner.Text()
		}
		close(lines)
	}()
	deadline := time.After(15 * time.Second)
	for i := 0; i < 3; i++ {
		select {
		case line, ok := <-lines:
			if !ok {
				t.Fatalf("proses anak berakhir sebelum siap (baris %d)", i)
			}
			key, value, found := strings.Cut(line, " ")
			if !found {
				t.Fatalf("baris anak tak dikenal: %q", line)
			}
			switch key {
			case "ADDR":
				child.addr = value
			case "BOOTSTRAP":
				child.bootstrap = value
			case "OPERATOR":
				child.operator = value
			}
		case <-deadline:
			t.Fatal("proses anak tidak siap dalam 15 detik")
		}
	}
	if child.addr == "" || child.bootstrap == "" || child.operator == "" {
		t.Fatalf("info anak tidak lengkap: %+v", child)
	}
	return child
}

func (c *qualChild) do(t *testing.T, method, path, token string, body any) (int, []byte) {
	t.Helper()
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		reader = strings.NewReader(string(raw))
	}
	req, err := http.NewRequest(method, "http://"+c.addr+path, reader)
	if err != nil {
		t.Fatal(err)
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, path, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, raw
}

// TestQualificationSeparateProcessFlow menjalankan enroll, deploy,
// report-ready, deploy kedua, rollback, drain, dan retire melintasi
// batas proses OS sungguhan (kontrol di proses anak, operator di
// proses induk). Ini bukti loopback multi-proses; klaim multi-host
// terpisah tetap catalogue di panduan kualifikasi sebagai belum
// terverifikasi tanpa mesin kedua.
func TestQualificationSeparateProcessFlow(t *testing.T) {
	child := startQualificationChild(t)
	base := "/fleet/v1/clusters/cluster-a"
	instanceBase := base + "/groups/inference/instances/worker-1"

	status, _ := child.do(t, "GET", "/fleet/v1/healthz", "", nil)
	if status != 200 {
		t.Fatalf("healthz lintas proses: %d", status)
	}

	// Enroll operator-mediated dengan bootstrap secret dari anak.
	enrollPayload := map[string]any{
		"request_id": "req-1",
		"config": map[string]any{
			"schema_version": 1, "cluster_id": "cluster-a", "group_id": "inference",
			"instance_id": "worker-1", "trust_domain": "prod.example", "expected_generation": 1,
		},
		"bootstrap_secret": child.bootstrap,
	}
	status, raw := child.do(t, "POST", instanceBase+"/enroll", child.operator, enrollPayload)
	if status != 200 {
		t.Fatalf("enroll lintas proses: %d %s", status, raw)
	}
	workerSecret, _ := decodeMap(t, raw)["worker_secret"].(string)
	if workerSecret == "" {
		t.Fatalf("worker_secret kosong: %s", raw)
	}

	// Duplicate enrollment lintas proses (T31.5): replay request yang
	// persis sama bersifat idempoten — 200 already_enrolled tanpa
	// secret baru; request baru untuk instance yang sudah aktif
	// ditolak konflik 409. Keduanya tanpa enrollment kedua.
	status, raw = child.do(t, "POST", instanceBase+"/enroll", child.operator, enrollPayload)
	if status != 200 || decodeMap(t, raw)["already_enrolled"] != true || decodeMap(t, raw)["worker_secret"] != nil {
		t.Fatalf("replay enroll idempoten: %d %s", status, raw)
	}
	duplicatePayload := map[string]any{
		"request_id":       "req-2",
		"config":           enrollPayload["config"],
		"bootstrap_secret": child.bootstrap,
	}
	status, _ = child.do(t, "POST", instanceBase+"/enroll", child.operator, duplicatePayload)
	if status != 409 {
		t.Fatalf("enroll duplikat request baru: %d, want 409", status)
	}

	// Deploy pertama (unsigned lokal pada anak) lalu report revision
	// dengan credential worker itu sendiri sampai ready.
	manifest1 := validDeploymentManifest()
	status, raw = child.do(t, "POST", base+"/groups/inference/deployments", child.operator, map[string]any{
		"manifest": manifest1,
		"reports":  []fleet.CapabilityReport{validReport(time.Now())},
	})
	if status != 200 {
		t.Fatalf("deploy1: %d %s", status, raw)
	}
	generation := decodeMap(t, raw)["generation"].(float64)
	status, raw = child.do(t, "POST", instanceBase+"/report-revision", workerSecret, map[string]any{
		"revision": manifest1.Revision, "generation": generation,
	})
	if status != 200 || decodeMap(t, raw)["state"] != "ready" {
		t.Fatalf("report-revision harus ready: %d %s", status, raw)
	}

	// Deploy kedua lalu rollback ke known-good pertama.
	manifest2 := validDeploymentManifest()
	manifest2.ManifestID = "deploy-2"
	manifest2.Revision.ConfigRevision = "cfg-9"
	status, raw = child.do(t, "POST", base+"/groups/inference/deployments", child.operator, map[string]any{
		"manifest": manifest2,
		"reports":  []fleet.CapabilityReport{validReport(time.Now())},
	})
	if status != 200 {
		t.Fatalf("deploy2: %d %s", status, raw)
	}
	status, raw = child.do(t, "POST", base+"/groups/inference/deployment/rollback", child.operator, nil)
	if status != 200 || decodeMap(t, raw)["manifest_id"] != "deploy-1" {
		t.Fatalf("rollback lintas proses: %d %s", status, raw)
	}

	// Drain worker dengan credential operator, lalu progress nol.
	status, raw = child.do(t, "POST", instanceBase+"/drain", child.operator, map[string]any{
		"active_sessions": 1, "streaming": 0,
	})
	if status != 200 {
		t.Fatalf("drain: %d %s", status, raw)
	}
	status, raw = child.do(t, "POST", instanceBase+"/drain-progress", child.operator, map[string]any{
		"active_sessions": 0, "streaming": 0,
	})
	if status != 200 || decodeMap(t, raw)["state"] != "completed" {
		t.Fatalf("drain-progress: %d %s", status, raw)
	}
	status, raw = child.do(t, "POST", instanceBase+"/retire", child.operator, nil)
	if status != 200 || decodeMap(t, raw)["revoked"] != true {
		t.Fatalf("retire: %d %s", status, raw)
	}

	// Bunuh proses anak: dari sudut klien ini tak terjangkau.
	_ = child.cmd.Process.Kill()
	if err := child.cmd.Wait(); err != nil {
		t.Logf("wait anak: %v (kill disengaja)", err)
	}
	req, _ := http.NewRequest("GET", "http://"+child.addr+"/fleet/v1/healthz", nil)
	client := &http.Client{Timeout: 3 * time.Second}
	if _, err := client.Do(req); err == nil {
		t.Fatal("proses yang dibunuh masih menjawab; partisi/crash tak terdeteksi klien")
	}
}

// TestQualificationTwoHostOptIn adalah harness dua-host opt-in: hanya
// berjalan bila FLEET_QUAL_TWOHOST_URL menunjuk controller di host
// lain (dan FLEET_QUAL_TWOHOST_TOKEN memuat secret operator). Tanpa
// keduanya test di-skip secara eksplisit. Alur penuh enroll/deploy/
// drain/rollback dua-host dijalankan operator dengan fleetctl sesuai
// runbook pada panduan kualifikasi; harness ini adalah smoke check
// read-only bahwa controller jauh tersebut hidup dan mengautentikasi.
func TestQualificationTwoHostOptIn(t *testing.T) {
	baseURL := strings.TrimRight(os.Getenv("FLEET_QUAL_TWOHOST_URL"), "/")
	token := os.Getenv("FLEET_QUAL_TWOHOST_TOKEN")
	if baseURL == "" || token == "" {
		t.Skip("skip: set FLEET_QUAL_TWOHOST_URL and FLEET_QUAL_TWOHOST_TOKEN to run the two-host smoke check")
	}
	// Guard T31.1: URL loopback ditolak fail-closed kecuali rehearsal
	// lokal dinyatakan eksplisit; hasil rehearsal bukan bukti kualifikasi.
	if u, err := url.Parse(baseURL); err == nil && os.Getenv("FLEET_QUAL_ALLOW_LOOPBACK") != "1" {
		host := u.Hostname()
		if strings.EqualFold(host, "localhost") {
			t.Fatalf("FLEET_QUAL_TWOHOST_URL %q adalah loopback; run kualifikasi T31 wajib host fisik terpisah (set FLEET_QUAL_ALLOW_LOOPBACK=1 hanya untuk rehearsal lokal, bukan bukti kualifikasi)", baseURL)
		}
		if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
			t.Fatalf("FLEET_QUAL_TWOHOST_URL %q adalah loopback; run kualifikasi T31 wajib host fisik terpisah (set FLEET_QUAL_ALLOW_LOOPBACK=1 hanya untuk rehearsal lokal, bukan bukti kualifikasi)", baseURL)
		}
	}
	client := &http.Client{Timeout: 10 * time.Second}
	// FLEET_MEASURE (T31.6): durasi round-trip per operasi smoke untuk
	// dikumpulkan per trial; body dan kredensial tidak dicetak.
	measureStart := time.Now()
	resp, err := client.Get(baseURL + "/fleet/v1/healthz")
	if err != nil {
		t.Fatalf("two-host healthz: %v", err)
	}
	resp.Body.Close()
	t.Logf("FLEET_MEASURE op=healthz duration_ms=%.3f status=%d", float64(time.Since(measureStart))/float64(time.Millisecond), resp.StatusCode)
	if resp.StatusCode != 200 {
		t.Fatalf("two-host healthz status = %d", resp.StatusCode)
	}
	req, _ := http.NewRequest("GET", baseURL+"/fleet/v1/clusters/cluster-a/workers", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	measureStart = time.Now()
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("two-host workers: %v", err)
	}
	resp.Body.Close()
	t.Logf("FLEET_MEASURE op=workers duration_ms=%.3f status=%d", float64(time.Since(measureStart))/float64(time.Millisecond), resp.StatusCode)
	if resp.StatusCode != 200 {
		t.Fatalf("two-host workers status = %d (token operator fleet:inspect ditolak?)", resp.StatusCode)
	}

	// Negatif T31.5 (read-only, aman terhadap controller jauh): tanpa
	// kredensial dan dengan token salah sama-sama ditolak 401.
	for _, tc := range []struct {
		name   string
		header string
	}{
		{"tanpa kredensial", ""},
		{"token salah", "Bearer token-salah-bukan-secret-nyata"},
	} {
		req, _ := http.NewRequest("GET", baseURL+"/fleet/v1/clusters/cluster-a/workers", nil)
		if tc.header != "" {
			req.Header.Set("Authorization", tc.header)
		}
		resp, err := client.Do(req)
		if err != nil {
			t.Fatalf("two-host workers %s: %v", tc.name, err)
		}
		resp.Body.Close()
		if resp.StatusCode != 401 {
			t.Fatalf("two-host workers %s status = %d, want 401 ditolak", tc.name, resp.StatusCode)
		}
	}

	// Diagnostics terautentikasi membalas 200 dan tidak memantulkan
	// token operator ke body (pesan kegagalan sengaja generik).
	req, _ = http.NewRequest("GET", baseURL+"/fleet/v1/diagnostics", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	measureStart = time.Now()
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("two-host diagnostics: %v", err)
	}
	diagBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	t.Logf("FLEET_MEASURE op=diagnostics duration_ms=%.3f status=%d body_bytes=%d", float64(time.Since(measureStart))/float64(time.Millisecond), resp.StatusCode, len(diagBody))
	if resp.StatusCode != 200 {
		t.Fatalf("two-host diagnostics status = %d (token operator fleet:inspect ditolak?)", resp.StatusCode)
	}
	if strings.Contains(string(diagBody), token) {
		t.Fatal("diagnostics membocorkan token operator ke body")
	}
}
