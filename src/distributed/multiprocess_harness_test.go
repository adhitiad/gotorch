package distributed

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	mpWorkerEnv  = "GOTORCH_MP_WORKER"
	mpRankEnv    = "GOTORCH_MP_RANK"
	mpWorldEnv   = "GOTORCH_MP_WORLD"
	mpAddrsEnv   = "GOTORCH_MP_ADDRS"
	mpModeEnv    = "GOTORCH_MP_MODE"
	mpStepsEnv   = "GOTORCH_MP_STEPS"
	mpVectorEnv  = "GOTORCH_MP_VECTOR"
	mpWorkEnv    = "GOTORCH_MP_WORK"
	mpResultEnv  = "GOTORCH_MP_RESULT"
	mpReadyEnv   = "GOTORCH_MP_READY"
	mpStartEnv   = "GOTORCH_MP_START"
	mpTLSCertEnv = "GOTORCH_MP_TLS_CERT"
	mpTLSKeyEnv  = "GOTORCH_MP_TLS_KEY"
	mpTLSCAEnv   = "GOTORCH_MP_TLS_CA"
	mpKillEnv    = "GOTORCH_MP_KILLRANK"
)

type mpConfig struct {
	Rank       int
	World      int
	Steps      int
	Vector     int
	Work       uint64
	Mode       string
	Addrs      []string
	ResultFile string
	ReadyFile  string
	StartFile  string
	TLS        bool
	CertFile   string
	KeyFile    string
	CAFile     string
	KillRank   int
}

type mpResult struct {
	Rank       int
	OK         bool
	Elapsed    time.Duration
	Sync       time.Duration
	Compute    time.Duration
	Iterations uint64
	Sink       uint64
	Weight     float64
	Bias       float64
	Indices    []int
}

func readMPConfig() (mpConfig, error) {
	rank, err := strconv.Atoi(os.Getenv(mpRankEnv))
	if err != nil {
		return mpConfig{}, fmt.Errorf("rank: %w", err)
	}
	world, err := strconv.Atoi(os.Getenv(mpWorldEnv))
	if err != nil {
		return mpConfig{}, fmt.Errorf("world: %w", err)
	}
	if world < 1 || rank < 0 || rank >= world {
		return mpConfig{}, fmt.Errorf("rank %d/world %d tidak valid", rank, world)
	}
	addrs := strings.Split(os.Getenv(mpAddrsEnv), ",")
	if len(addrs) != world {
		return mpConfig{}, fmt.Errorf("jumlah alamat %d != world %d", len(addrs), world)
	}
	steps, _ := strconv.Atoi(os.Getenv(mpStepsEnv))
	vector, _ := strconv.Atoi(os.Getenv(mpVectorEnv))
	work, _ := strconv.ParseUint(os.Getenv(mpWorkEnv), 10, 64)
	resultFile := os.Getenv(mpResultEnv)
	if resultFile == "" {
		return mpConfig{}, fmt.Errorf("result file kosong")
	}
	killRank := -1
	if raw := os.Getenv(mpKillEnv); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil {
			return mpConfig{}, fmt.Errorf("kill rank: %w", err)
		}
		killRank = parsed
	}
	certFile := os.Getenv(mpTLSCertEnv)
	return mpConfig{
		Rank:       rank,
		World:      world,
		Steps:      steps,
		Vector:     vector,
		Work:       work,
		Mode:       os.Getenv(mpModeEnv),
		Addrs:      addrs,
		ResultFile: resultFile,
		ReadyFile:  os.Getenv(mpReadyEnv),
		StartFile:  os.Getenv(mpStartEnv),
		TLS:        certFile != "",
		CertFile:   certFile,
		KeyFile:    os.Getenv(mpTLSKeyEnv),
		CAFile:     os.Getenv(mpTLSCAEnv),
		KillRank:   killRank,
	}, nil
}

// mpRunOptions mengonfigurasi varian runMPWorkers: transport TLS bersama
// (semua field sertifikat terisi), pembunuhan satu rank setelah barrier
// (killRank rank>=1; 0 berarti tidak ada), dan toleransi kegagalan worker
// yang diharapkan (allowFailure).
type mpRunOptions struct {
	certFile     string
	keyFile      string
	caFile       string
	killRank     int
	allowFailure bool
}

func runMPWorkers(t *testing.T, world int, mode string, steps, vector int, work uint64, timeout time.Duration, optsList ...mpRunOptions) []mpResult {
	t.Helper()
	var opts mpRunOptions
	if len(optsList) > 0 {
		opts = optsList[0]
	}
	addrs := reserveLoopbackAddrs(t, world)
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	runCtx, runCancel := context.WithCancel(ctx)
	defer runCancel()

	dir := t.TempDir()
	startFile := filepath.Join(dir, "start")
	type process struct {
		cmd       *exec.Cmd
		out       *bytes.Buffer
		result    string
		readyFile string
		err       error
	}
	processes := make([]process, world)
	for rank := 0; rank < world; rank++ {
		resultFile := filepath.Join(dir, fmt.Sprintf("result-%d.txt", rank))
		readyFile := filepath.Join(dir, fmt.Sprintf("ready-%d", rank))
		cmd := exec.CommandContext(runCtx, os.Args[0], "-test.run=^TestMPWorkerProcess$", "-test.count=1")
		cmd.Env = append(os.Environ(),
			mpWorkerEnv+"=1",
			fmt.Sprintf("%s=%d", mpRankEnv, rank),
			fmt.Sprintf("%s=%d", mpWorldEnv, world),
			fmt.Sprintf("%s=%s", mpAddrsEnv, strings.Join(addrs, ",")),
			fmt.Sprintf("%s=%s", mpModeEnv, mode),
			fmt.Sprintf("%s=%d", mpStepsEnv, steps),
			fmt.Sprintf("%s=%d", mpVectorEnv, vector),
			fmt.Sprintf("%s=%d", mpWorkEnv, work),
			fmt.Sprintf("%s=%s", mpResultEnv, resultFile),
			fmt.Sprintf("%s=%s", mpReadyEnv, readyFile),
			fmt.Sprintf("%s=%s", mpStartEnv, startFile),
		)
		if opts.certFile != "" {
			cmd.Env = append(cmd.Env,
				mpTLSCertEnv+"="+opts.certFile,
				mpTLSKeyEnv+"="+opts.keyFile,
				mpTLSCAEnv+"="+opts.caFile,
			)
		}
		if opts.killRank != 0 {
			cmd.Env = append(cmd.Env, fmt.Sprintf("%s=%d", mpKillEnv, opts.killRank))
		}
		out := &bytes.Buffer{}
		cmd.Stdout = out
		cmd.Stderr = out
		if err := cmd.Start(); err != nil {
			t.Fatalf("start worker %d: %v", rank, err)
		}
		processes[rank] = process{cmd: cmd, out: out, result: resultFile, readyFile: readyFile}
	}

	readyDeadline := time.Now().Add(30 * time.Second)
	for {
		ready := 0
		for rank := range processes {
			if _, err := os.Stat(processes[rank].readyFile); err == nil {
				ready++
			}
		}
		if ready == world {
			break
		}
		if time.Now().After(readyDeadline) {
			runCancel()
			t.Fatalf("timeout menunggu %d/%d worker siap", ready, world)
		}
		time.Sleep(2 * time.Millisecond)
	}
	if err := os.WriteFile(startFile, []byte("start"), 0o600); err != nil {
		t.Fatalf("tulis start barrier: %v", err)
	}

	var waitGroup sync.WaitGroup
	for rank := range processes {
		rank := rank
		waitGroup.Add(1)
		go func() {
			defer waitGroup.Done()
			processes[rank].err = processes[rank].cmd.Wait()
		}()
	}
	waitGroup.Wait()

	failed := false
	var report strings.Builder
	for rank := range processes {
		if processes[rank].err != nil {
			failed = true
		}
		fmt.Fprintf(&report, "--- worker %d err=%v ---\n%s\n", rank, processes[rank].err, processes[rank].out.String())
	}
	if failed && !opts.allowFailure {
		t.Fatalf("worker multi-process gagal\n%s", report.String())
	}
	results := make([]mpResult, 0, world)
	for rank := range processes {
		if processes[rank].err != nil {
			results = append(results, mpResult{Rank: rank, OK: false})
			continue
		}
		if _, statErr := os.Stat(processes[rank].result); statErr != nil && opts.allowFailure {
			results = append(results, mpResult{Rank: rank, OK: false})
			continue
		}
		results = append(results, readMPResult(t, processes[rank].result))
	}
	return results
}

func mpBarrier(t *testing.T, cfg mpConfig) {
	t.Helper()
	if cfg.ReadyFile == "" || cfg.StartFile == "" {
		return
	}
	if err := os.WriteFile(cfg.ReadyFile, []byte("ready"), 0o600); err != nil {
		t.Fatalf("tulis ready barrier: %v", err)
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		if _, err := os.Stat(cfg.StartFile); err == nil {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("timeout menunggu start barrier")
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func reserveLoopbackAddrs(t *testing.T, count int) []string {
	t.Helper()
	listeners := make([]net.Listener, count)
	addrs := make([]string, count)
	for i := 0; i < count; i++ {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("reserve alamat %d: %v", i, err)
		}
		listeners[i] = listener
		addrs[i] = listener.Addr().String()
	}
	for _, listener := range listeners {
		_ = listener.Close()
	}
	return addrs
}

func writeMPResult(t *testing.T, path string, result mpResult) {
	t.Helper()
	line := fmt.Sprintf("rank=%d ok=%t elapsed_ns=%d sync_ns=%d compute_ns=%d iterations=%d sink=%d weight=%.9g bias=%.9g",
		result.Rank, result.OK, result.Elapsed.Nanoseconds(), result.Sync.Nanoseconds(),
		result.Compute.Nanoseconds(), result.Iterations, result.Sink, result.Weight, result.Bias)
	if len(result.Indices) > 0 {
		parts := make([]string, len(result.Indices))
		for i, index := range result.Indices {
			parts[i] = strconv.Itoa(index)
		}
		line += " indices=" + strings.Join(parts, ",")
	}
	line += "\n"
	if err := os.WriteFile(path, []byte(line), 0o600); err != nil {
		t.Fatalf("tulis hasil worker: %v", err)
	}
}

func readMPResult(t *testing.T, path string) mpResult {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("baca hasil worker %s: %v", path, err)
	}
	result := mpResult{}
	for _, field := range strings.Fields(string(data)) {
		key, raw, ok := strings.Cut(field, "=")
		if !ok {
			continue
		}
		switch key {
		case "rank":
			result.Rank, _ = strconv.Atoi(raw)
		case "ok":
			result.OK, _ = strconv.ParseBool(raw)
		case "elapsed_ns":
			result.Elapsed = durationFromString(raw)
		case "sync_ns":
			result.Sync = durationFromString(raw)
		case "compute_ns":
			result.Compute = durationFromString(raw)
		case "iterations":
			result.Iterations, _ = strconv.ParseUint(raw, 10, 64)
		case "sink":
			result.Sink, _ = strconv.ParseUint(raw, 10, 64)
		case "weight":
			result.Weight, _ = strconv.ParseFloat(raw, 64)
		case "bias":
			result.Bias, _ = strconv.ParseFloat(raw, 64)
		case "indices":
			if raw != "" {
				for _, part := range strings.Split(raw, ",") {
					index, err := strconv.Atoi(part)
					if err == nil {
						result.Indices = append(result.Indices, index)
					}
				}
			}
		}
	}
	return result
}

func durationFromString(raw string) time.Duration {
	value, err := strconv.ParseInt(raw, 10, 64)
	if err != nil {
		return 0
	}
	return time.Duration(value)
}

func medianDuration(values []time.Duration) time.Duration {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]time.Duration(nil), values...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	return sorted[len(sorted)/2]
}
