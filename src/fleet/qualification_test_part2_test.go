package fleet_test

import (
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"testing"
	"time"
)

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
