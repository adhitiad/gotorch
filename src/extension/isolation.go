package extension

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// MaxProcessOutputBytes membatasi output JSON dari proses extension.
	MaxProcessOutputBytes = 1 << 20
	// MaxProcessArgs membatasi jumlah argumen proses extension.
	MaxProcessArgs = 16
	// MaxProcessArgBytes membatasi panjang satu argumen proses extension.
	MaxProcessArgBytes = 256
	// MaxProcessPathBytes membatasi panjang path command proses extension.
	MaxProcessPathBytes = 1024
	// DefaultProcessTimeout adalah batas waktu default proses extension.
	DefaultProcessTimeout = 5 * time.Second
)

var (
	// ErrProcessIsolation menandakan eksekusi proses extension gagal atau tidak aman.
	ErrProcessIsolation = errors.New("gotorch: extension process isolation failed")
)

// IsolationMode menyatakan batas eksekusi extension.
type IsolationMode string

const (
	// IsolationInProcessTrusted menjalankan extension terkompilasi di proses yang sama.
	// Mode ini hanya untuk kode tepercaya.
	IsolationInProcessTrusted IsolationMode = "in-process-trusted"
	// IsolationProcess menjalankan pertukaran metadata/conformance lewat proses terpisah.
	IsolationProcess IsolationMode = "process-isolated"
)

func (m IsolationMode) Valid() bool {
	return m == IsolationInProcessTrusted || m == IsolationProcess
}

// ProcessRequest adalah permintaan JSON terbatas ke proses extension.
// Protokol ini hanya untuk metadata/conformance; bukan pemuatan kode.
type ProcessRequest struct {
	Op string `json:"op"`
}

// ProcessRunner menjalankan request extension di batas proses terpisah.
type ProcessRunner interface {
	Run(ctx context.Context, req ProcessRequest) ([]byte, error)
}

// ExecRunner menjalankan command extension lokal tanpa shell.
type ExecRunner struct {
	Path       string
	Args       []string
	MaxOutput  int64
	Timeout    time.Duration
	LookPath   func(string) (string, error)
	CommandCtx func(context.Context, string, ...string) *exec.Cmd
}

func (r ExecRunner) withDefaults() ExecRunner {
	if r.MaxOutput <= 0 {
		r.MaxOutput = MaxProcessOutputBytes
	}
	if r.Timeout <= 0 {
		r.Timeout = DefaultProcessTimeout
	}
	if r.LookPath == nil {
		r.LookPath = exec.LookPath
	}
	if r.CommandCtx == nil {
		r.CommandCtx = exec.CommandContext
	}
	return r
}

func (r ExecRunner) Validate() error {
	r = r.withDefaults()
	if strings.TrimSpace(r.Path) == "" || len(r.Path) > MaxProcessPathBytes {
		return fmt.Errorf("%w: process path must be set", errs.ErrInvalidArgument)
	}
	if len(r.Args) > MaxProcessArgs {
		return fmt.Errorf("%w: process arg count exceeds %d", errs.ErrInvalidArgument, MaxProcessArgs)
	}
	for i, arg := range r.Args {
		if len(arg) > MaxProcessArgBytes || strings.ContainsRune(arg, 0) {
			return fmt.Errorf("%w: process arg %d is invalid", errs.ErrInvalidArgument, i)
		}
	}
	if r.MaxOutput <= 0 || r.MaxOutput > MaxProcessOutputBytes {
		return fmt.Errorf("%w: process output limit is invalid", errs.ErrInvalidArgument)
	}
	if r.Timeout <= 0 {
		return fmt.Errorf("%w: process timeout is invalid", errs.ErrInvalidArgument)
	}
	return nil
}

// Run mengeksekusi proses extension dengan stdin JSON dan stdout JSON terbatas.
// Stderr tidak dipercaya sebagai data terstruktur; ia hanya disertakan ringkas
// saat proses gagal.
func (r ExecRunner) Run(ctx context.Context, req ProcessRequest) ([]byte, error) {
	r = r.withDefaults()
	if err := r.Validate(); err != nil {
		return nil, err
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	switch req.Op {
	case "describe", "conformance":
	default:
		return nil, fmt.Errorf("%w: unsupported process op %q", errs.ErrInvalidArgument, req.Op)
	}
	path, err := r.LookPath(r.Path)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrProcessIsolation, err)
	}
	ctx, cancel := context.WithTimeout(ctx, r.Timeout)
	defer cancel()
	cmd := r.CommandCtx(ctx, path, r.Args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &limitWriter{w: &stdout, max: r.MaxOutput}
	cmd.Stderr = &limitWriter{w: &stderr, max: 4096}
	payload, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("%w: encode request: %v", ErrProcessIsolation, err)
	}
	cmd.Stdin = bytes.NewReader(payload)
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("%w: %s", ErrProcessIsolation, msg)
	}
	out := stdout.Bytes()
	if int64(len(out)) > r.MaxOutput {
		return nil, fmt.Errorf("%w: output exceeds %d bytes", ErrProcessIsolation, r.MaxOutput)
	}
	return out, nil
}

type limitWriter struct {
	w   io.Writer
	max int64
	n   int64
}

func (l *limitWriter) Write(p []byte) (int, error) {
	if l.n+int64(len(p)) > l.max {
		remaining := l.max - l.n
		if remaining > 0 {
			_, _ = l.w.Write(p[:remaining])
			l.n = l.max
		}
		return 0, fmt.Errorf("output exceeds %d bytes", l.max)
	}
	n, err := l.w.Write(p)
	l.n += int64(n)
	return n, err
}
