package fleet_test

import (
	"bytes"
	"net/http"
	"testing"
)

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
