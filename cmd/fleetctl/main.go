package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

// maxFleetctlFileBytes membatasi file input perintah (desired,
// deployment, enroll request). File dibaca sebelum dikirim sebagai
// badan request; server juga menegakkan batasnya sendiri.
const maxFleetctlFileBytes = 1 << 20

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func usageText() string {
	return `fleetctl - operator CLI for the fleet control-plane API

Usage:
  fleetctl -server URL [-token-env NAME] [-timeout DUR] <command> [args]

Commands:
  health                                          public health check (no auth needed)
  diagnostics                                     aggregate counts (fleet:inspect)
  desired-get <cluster>                           show desired state (fleet:inspect)
  desired-put <cluster> <desired.json>            store desired state, generation-fenced (fleet:configure)
  workers <cluster>                               list worker views (fleet:inspect)
  worker <cluster> <group> <instance>             show one worker (fleet:inspect)
  enroll <enroll.json>                            enroll a worker; file holds request_id, config, bootstrap_secret (fleet:enroll)
  deploy <cluster> <group> <deploy.json>          apply deployment manifest {manifest, reports} (fleet:deploy)
  deployment <cluster> <group>                    deployment status view (fleet:inspect)
  deployment-history <cluster> <group>            deployment history (fleet:inspect)
  rollback <cluster> <group>                      rollback to known-good (fleet:rollback)
  rollout <cluster> <group>                       rollout status (fleet:inspect)
  quarantine <cluster> <group>                    active quarantine records (fleet:inspect)
  drain <cluster> <group> <instance> <active> <streaming>        start drain (fleet:drain)
  drain-progress <cluster> <group> <instance> <active> <streaming> report drain load (fleet:drain)
  release <cluster> <group> <instance> <kv_bytes> [model@rev,...] release resources after cleanup (fleet:drain)
  retire <cluster> <group> <instance>             retire after drain (fleet:retire + fleet:revoke)
  requalify <cluster> <group> <instance> <streak> <latest_kind> <latest_rfc3339> [--operator]
                                                  clear quarantine (fleet:requalify)

The bearer token is read from the environment variable named by
-token-env (default GOTORCH_FLEET_TOKEN), never from argv. Plaintext
HTTP to a non-loopback server requires -allow-plaintext explicitly.`
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("fleetctl", flag.ContinueOnError)
	fs.SetOutput(stderr)
	server := fs.String("server", "", "control-plane base URL (required)")
	tokenEnv := fs.String("token-env", "GOTORCH_FLEET_TOKEN", "environment variable holding the bearer token")
	timeout := fs.Duration("timeout", 30*time.Second, "request timeout")
	allowPlaintext := fs.Bool("allow-plaintext", false, "allow plaintext HTTP to a non-loopback server")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	rest := fs.Args()
	if *server == "" || len(rest) == 0 {
		fmt.Fprintln(stderr, usageText())
		return 2
	}
	if *timeout <= 0 {
		fmt.Fprintln(stderr, "error: -timeout must be positive")
		return 2
	}
	client, err := NewClient(*server, os.Getenv(*tokenEnv), nil)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if strings.HasPrefix(*server, "http://") && !isLoopbackURL(*server) && !*allowPlaintext {
		fmt.Fprintln(stderr, "error: refusing plaintext HTTP to a non-loopback server; use https or pass -allow-plaintext")
		return 2
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()
	return dispatch(ctx, client, *tokenEnv, rest, stdout, stderr)
}

func isLoopbackURL(raw string) bool {
	host := raw
	if idx := strings.Index(host, "://"); idx >= 0 {
		host = host[idx+3:]
	}
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	if ip := net.ParseIP(host); ip != nil {
		return ip.IsLoopback()
	}
	return host == "localhost"
}

func dispatch(ctx context.Context, client *Client, tokenEnv string, args []string, stdout, stderr io.Writer) int {
	command, rest := args[0], args[1:]
	// clusterPath menyusun path request dengan escaping per subsegmen:
	// pemisah "/" yang memang dimaksudkan sebagai subpath statis (prefix,
	// "deployment/history") tetap dipertahankan, sedangkan nilai buatan
	// pemanggil (ID cluster/group/instance dari argumen CLI atau berkas
	// enroll) tidak dapat lolos keluar dari segmennya melalui karakter
	// khusus URL maupun segmen "." / "..".
	clusterPath := func(prefix string, parts ...string) string {
		segments := append([]string{prefix}, parts...)
		escaped := make([]string, 0, len(segments))
		for _, segment := range segments {
			for _, sub := range strings.Split(segment, "/") {
				switch sub {
				case ".":
					escaped = append(escaped, "%2E")
				case "..":
					escaped = append(escaped, "%2E%2E")
				default:
					escaped = append(escaped, url.PathEscape(sub))
				}
			}
		}
		return "/" + strings.Join(escaped, "/")
	}
	requireToken := func() bool {
		if client.Token == "" {
			fmt.Fprintf(stderr, "error: bearer token environment variable %s is not set\n", tokenEnv)
			return false
		}
		return true
	}
	needArgs := func(n int) bool {
		if len(rest) < n {
			fmt.Fprintf(stderr, "error: %s needs %d argument(s)\n", command, n)
			fmt.Fprintln(stderr, usageText())
			return false
		}
		return true
	}
	var method, path string
	var body any
	switch command {
	case "health":
		method, path = http.MethodGet, "/fleet/v1/healthz"
	case "diagnostics":
		if !requireToken() {
			return 2
		}
		method, path = http.MethodGet, "/fleet/v1/diagnostics"
	case "desired-get":
		if !needArgs(1) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "desired")
	case "desired-put":
		if !needArgs(2) || !requireToken() {
			return 2
		}
		raw, err := readBoundedFile(rest[1])
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 2
		}
		return callRaw(ctx, client, http.MethodPut, clusterPath("fleet/v1/clusters", rest[0], "desired"), raw, stdout, stderr)
	case "workers":
		if !needArgs(1) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "workers")
	case "worker":
		if !needArgs(3) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "instances", rest[2])
	case "enroll":
		if !needArgs(1) || !requireToken() {
			return 2
		}
		raw, err := readBoundedFile(rest[0])
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 2
		}
		enrollPath, err := enrollPathFromBody(raw)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 2
		}
		return callRaw(ctx, client, http.MethodPost, enrollPath, raw, stdout, stderr)
	case "deploy":
		if !needArgs(3) || !requireToken() {
			return 2
		}
		raw, err := readBoundedFile(rest[2])
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 2
		}
		return callRaw(ctx, client, http.MethodPost, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "deployments"), raw, stdout, stderr)
	case "deployment":
		if !needArgs(2) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "deployment")
	case "deployment-history":
		if !needArgs(2) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "deployment/history")
	case "rollback":
		if !needArgs(2) || !requireToken() {
			return 2
		}
		method, path = http.MethodPost, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "deployment/rollback")
	case "rollout":
		if !needArgs(2) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "rollout")
	case "quarantine":
		if !needArgs(2) || !requireToken() {
			return 2
		}
		method, path = http.MethodGet, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "quarantine")
	case "drain", "drain-progress":
		if !needArgs(5) || !requireToken() {
			return 2
		}
		active, errA := strconv.Atoi(rest[3])
		streaming, errS := strconv.Atoi(rest[4])
		if errA != nil || errS != nil {
			fmt.Fprintln(stderr, "error: session counts must be integers")
			return 2
		}
		action := "drain"
		if command == "drain-progress" {
			action = "drain-progress"
		}
		method, path = http.MethodPost, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "instances", rest[2], action)
		body = map[string]any{"active_sessions": active, "streaming": streaming}
	case "release":
		if !needArgs(4) || !requireToken() {
			return 2
		}
		kvBytes, err := strconv.ParseInt(rest[3], 10, 64)
		if err != nil {
			fmt.Fprintln(stderr, "error: kv_bytes must be an integer")
			return 2
		}
		payload := map[string]any{"kv_bytes": kvBytes}
		if len(rest) > 4 && rest[4] != "" {
			models := make([]map[string]string, 0)
			for _, item := range strings.Split(rest[4], ",") {
				modelID, revision, found := strings.Cut(item, "@")
				if !found || modelID == "" || revision == "" {
					fmt.Fprintln(stderr, "error: models must be comma-separated model@revision")
					return 2
				}
				models = append(models, map[string]string{"model_id": modelID, "revision": revision})
			}
			payload["models"] = models
		}
		method, path = http.MethodPost, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "instances", rest[2], "release")
		body = payload
	case "retire":
		if !needArgs(3) || !requireToken() {
			return 2
		}
		method, path = http.MethodPost, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "instances", rest[2], "retire")
	case "requalify":
		if !needArgs(6) || !requireToken() {
			return 2
		}
		streak, err := strconv.Atoi(rest[3])
		if err != nil {
			fmt.Fprintln(stderr, "error: streak must be an integer")
			return 2
		}
		operator := false
		for _, extra := range rest[6:] {
			if extra == "--operator" {
				operator = true
			}
		}
		method, path = http.MethodPost, clusterPath("fleet/v1/clusters", rest[0], "groups", rest[1], "instances", rest[2], "requalify")
		body = map[string]any{
			"healthy_streak": streak, "latest_kind": rest[4],
			"latest_assessed_at": rest[5], "operator_approved": operator,
		}
	default:
		fmt.Fprintf(stderr, "error: unknown command %q\n", command)
		fmt.Fprintln(stderr, usageText())
		return 2
	}
	return callJSON(ctx, client, method, path, body, stdout, stderr)
}

func callJSON(ctx context.Context, client *Client, method, path string, body any, stdout, stderr io.Writer) int {
	status, raw, err := client.DoJSON(ctx, method, path, body)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	return printResponse(stdout, stderr, status, raw)
}

func callRaw(ctx context.Context, client *Client, method, path string, raw []byte, stdout, stderr io.Writer) int {
	status, body, err := client.DoRaw(ctx, method, path, raw)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	return printResponse(stdout, stderr, status, body)
}

func printResponse(stdout, stderr io.Writer, status int, body []byte) int {
	if status >= 400 {
		fmt.Fprintf(stderr, "error: server returned %d: %s\n", status, strings.TrimSpace(string(body)))
		return 1
	}
	var pretty bytes.Buffer
	if err := json.Indent(&pretty, body, "", "  "); err == nil {
		fmt.Fprintln(stdout, pretty.String())
	} else {
		fmt.Fprintln(stdout, strings.TrimSpace(string(body)))
	}
	return 0
}

func readBoundedFile(path string) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	raw, err := io.ReadAll(io.LimitReader(file, maxFleetctlFileBytes+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > maxFleetctlFileBytes {
		return nil, fmt.Errorf("file %s exceeds %d bytes", path, maxFleetctlFileBytes)
	}
	return raw, nil
}

func enrollPathFromBody(raw []byte) (string, error) {
	var peek struct {
		Config struct {
			ClusterID  string `json:"cluster_id"`
			GroupID    string `json:"group_id"`
			InstanceID string `json:"instance_id"`
		} `json:"config"`
	}
	if err := json.Unmarshal(raw, &peek); err != nil {
		return "", fmt.Errorf("invalid enroll file: %w", err)
	}
	if peek.Config.ClusterID == "" || peek.Config.GroupID == "" || peek.Config.InstanceID == "" {
		return "", fmt.Errorf("invalid enroll file: config identity is required")
	}
	// Nilai dari berkas (bukan argumen CLI) wajib diescape per segmen
	// seperti clusterPath: "/" di dalam ID tidak boleh menjadi subpath
	// baru, dan "?" tetaplah data, bukan awal query.
	escape := func(segment string) string {
		switch segment {
		case ".":
			return "%2E"
		case "..":
			return "%2E%2E"
		default:
			return url.PathEscape(segment)
		}
	}
	return "/fleet/v1/clusters/" + escape(peek.Config.ClusterID) +
		"/groups/" + escape(peek.Config.GroupID) +
		"/instances/" + escape(peek.Config.InstanceID) + "/enroll", nil
}
