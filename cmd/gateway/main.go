// Command gateway menjalankan HTTP inference API subset TASK_17 untuk
// satu model GGUF lokal: memuat model lewat loader inference yang sama
// dengan cmd/gguf, membungkusnya dengan adapter gateway.GGUFBackend, dan
// menyajikan /v1/chat/completions (termasuk SSE) di alamat yang diberikan.
//
// Dengan -worker, binary yang sama menyajikan protokol worker HTTP
// (/worker/chat, /worker/chat/stream, /worker/embed) untuk dipakai
// gateway.HTTPWorkerExecutor dari proses gateway lain.
//
// Default listen adalah loopback (127.0.0.1). Token bearer opsional dibaca
// dari environment (nama variabel dari -auth-token-env) agar rahasia tidak
// pernah lewat argv. Address non-loopback wajib TLS (-tls-cert/-tls-key,
// opsional -client-ca untuk mTLS) kecuali -allow-plaintext diberikan
// secara eksplisit.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/adhitiad/gotorch/src/gateway"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/inference"
	"github.com/adhitiad/gotorch/src/interop"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("gateway", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	path := fs.String("path", "", "GGUF file path (required)")
	modelID := fs.String("model", "", "model id (default: file base name without .gguf)")
	maxNew := fs.Int("max-new", 128, "max new tokens used to construct the generator")
	promptLimit := fs.Int("max-prompt-tokens", 512, "max prompt tokens enforced by the generator")
	tokenEnv := fs.String("auth-token-env", "GOTORCH_GATEWAY_TOKEN", "environment variable holding the optional bearer token")
	workerMode := fs.Bool("worker", false, "serve the worker HTTP protocol instead of the inference API")
	tlsCert := fs.String("tls-cert", "", "TLS server certificate file (PEM)")
	tlsKey := fs.String("tls-key", "", "TLS server key file (PEM)")
	clientCA := fs.String("client-ca", "", "CA file requiring verified client certificates (mTLS)")
	allowPlaintext := fs.Bool("allow-plaintext", false, "allow plaintext HTTP on a non-loopback address")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *path == "" {
		fmt.Fprintln(stderr, "error: -path is required")
		return 2
	}
	if *maxNew < 1 || *promptLimit < 1 {
		fmt.Fprintln(stderr, "error: -max-new and -max-prompt-tokens must be positive")
		return 2
	}
	tlsEnabled := *tlsCert != "" || *tlsKey != "" || *clientCA != ""
	if tlsEnabled && (*tlsCert == "" || *tlsKey == "") {
		fmt.Fprintln(stderr, "error: -tls-cert and -tls-key must both be set")
		return 2
	}
	if !tlsEnabled && !*allowPlaintext && !isLoopbackAddr(*addr) {
		fmt.Fprintln(stderr, "error: refusing plaintext HTTP on non-loopback address; set -tls-cert/-tls-key or pass -allow-plaintext")
		return 2
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	gen, model, cleanup, totalTokens, err := loadGenerator(ctx, *path, *maxNew, *promptLimit)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}
	defer cleanup()

	authToken := os.Getenv(*tokenEnv)
	backend, err := gateway.GGUFBackend(gen)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 1
	}

	mode := "gateway"
	var handler http.Handler
	if *workerMode {
		mode = "worker"
		workerHandler, err := gateway.NewWorkerHandler(gateway.WorkerHandlerConfig{Chat: backend, Token: authToken})
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		handler = workerHandler
	} else {
		srv, err := gateway.NewServer([]gateway.Model{{
			ID: srvModelID(*modelID, *path), Chat: backend,
			ContextLimit: firstPositive(int(model.Descriptor().MaxPositionEmbeddings), totalTokens),
		}}, gateway.Config{AuthToken: authToken})
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		handler = srv.Handler()
	}

	httpSrv := &http.Server{
		Addr:              *addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	scheme := "http"
	if tlsEnabled {
		cfg, err := gateway.ServerTLSConfig(*tlsCert, *tlsKey, *clientCA)
		if err != nil {
			fmt.Fprintln(stderr, "error:", err)
			return 1
		}
		httpSrv.TLSConfig = cfg
		scheme = "https"
	}

	authState := "disabled"
	if authToken != "" {
		authState = "bearer"
	}
	fmt.Fprintf(stdout, "gateway listening addr=%s model=%s auth=%s scheme=%s mode=%s\n",
		*addr, srvModelID(*modelID, *path), authState, scheme, mode)

	serveErr := make(chan error, 1)
	go func() {
		if tlsEnabled {
			serveErr <- httpSrv.ListenAndServeTLS("", "")
		} else {
			serveErr <- httpSrv.ListenAndServe()
		}
	}()
	select {
	case err := <-serveErr:
		if err != nil {
			fmt.Fprintln(stderr, "error: serve:", err)
			return 1
		}
		return 0
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := httpSrv.Shutdown(shutdownCtx); err != nil {
			fmt.Fprintln(stderr, "error: shutdown:", err)
			return 1
		}
		return 0
	}
}

// isLoopbackAddr melaporkan apakah addr hanya terikat ke loopback
// (localhost, 127.0.0.0/8, ::1). Host kosong (semua interface) bukan loopback.
func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func srvModelID(flagValue, path string) string {
	if strings.TrimSpace(flagValue) != "" {
		return flagValue
	}
	base := filepath.Base(path)
	return strings.TrimSuffix(base, ".gguf")
}

// loadGenerator memuat satu model GGUF dan membangun generator teksnya.
// Tokenizer wajib terikat dari metadata GGUF: tidak ada fallback tokenizer
// demo seperti CLI cmd/gguf karena ini jalur serving. Cleanup yang
// dikembalikan menutup model; pemanggil wajib menjalankannya setelah
// server berhenti.
func loadGenerator(ctx context.Context, path string, maxNew, promptLimit int) (*inference.GGUFGenerator, inference.LoadedModel, func(), int, error) {
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		return nil, nil, nil, 0, fmt.Errorf("parse GGUF: %w", err)
	}
	defer file.Close()

	tensorInfos := make([]inference.TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			return nil, nil, nil, 0, fmt.Errorf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, inference.TensorInfo{
			Name:       info.Name,
			DType:      "F32",
			Dimensions: dims,
			ByteSize:   info.ByteSize,
			QuantType:  "none",
		})
	}
	art := &inference.ModelArtifact{Format: inference.ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := inference.NewGGUFModelLoader(art, file, inference.LoadOptions{})
	if err != nil {
		return nil, nil, nil, 0, fmt.Errorf("create loader: %w", err)
	}
	model, err := loader.Load(ctx)
	if err != nil {
		return nil, nil, nil, 0, fmt.Errorf("load model: %w", err)
	}
	cleanup := func() { _ = model.Close(context.Background()) }

	tok := model.Tokenizer()
	if tok == nil {
		cleanup()
		return nil, nil, nil, 0, fmt.Errorf("model has no tokenizer bound in GGUF metadata; gateway requires one")
	}

	totalTokens := promptLimit + maxNew
	if limit := model.Descriptor().MaxPositionEmbeddings; limit > 0 && limit < int64(totalTokens) {
		totalTokens = int(limit)
	}
	gen, err := inference.NewGGUFGenerator(model, tok, inference.GGUFGeneratorOptions{
		Limits: inference.TextLimits{
			MaxBatchSize:    1,
			MaxPromptTokens: promptLimit,
			MaxNewTokens:    maxNew,
			MaxTotalTokens:  totalTokens,
		},
		Sampling: generation.SamplingConfig{Temperature: 0, RepetitionPenalty: 1.0, Seed: 42},
	})
	if err != nil {
		cleanup()
		return nil, nil, nil, 0, fmt.Errorf("create generator: %w", err)
	}
	return gen, model, cleanup, totalTokens, nil
}

func firstPositive(values ...int) int {
	for _, v := range values {
		if v > 0 {
			return v
		}
	}
	return 0
}
