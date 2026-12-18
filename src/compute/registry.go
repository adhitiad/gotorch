package compute

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"
	"unicode"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Precedence bawaan registry CPU default. Nilai lebih kecil dipilih lebih
// dulu; nilai yang sama dipecahkan urutan pendaftaran.
const (
	KernelPrecedenceOpenBLAS  = 10
	KernelPrecedenceSIMD      = 20
	KernelPrecedenceReference = 30
)

// KernelIdentity adalah identitas stabil satu kernel/backend terdaftar:
// nama sama dengan Backend.Name, versi skema kernel, jenis backend, dan
// precedence seleksi eksplisit (lebih kecil lebih dulu).
type KernelIdentity struct {
	Name       string
	Version    int
	Backend    BackendKind
	Precedence int
}

// DispatchCandidate describes one backend considered during dispatch.
type DispatchCandidate struct {
	Name      string      `json:"name"`
	Kind      BackendKind `json:"kind"`
	Supported bool        `json:"supported"`
	Reason    string      `json:"reason,omitempty"`
}

// DispatchDecision is a structured, data-safe summary of backend selection.
// It contains only operation metadata and backend identities, never tensor values.
type DispatchDecision struct {
	Operation      string              `json:"operation"`
	DType          dtype.DType         `json:"dtype"`
	Layout         tensor.Layout       `json:"layout"`
	Selected       string              `json:"selected,omitempty"`
	Kind           BackendKind         `json:"kind,omitempty"`
	Fallback       bool                `json:"fallback"`
	FallbackReason string              `json:"fallback_reason,omitempty"`
	Candidates     []DispatchCandidate `json:"candidates,omitempty"`
}

type registeredKernel struct {
	identity KernelIdentity
	backend  Backend
	seq      int
}

// Registry selects the first compatible backend in deterministic precedence
// order (explicit precedence ascending, registration sequence breaks ties).
//
// Lock discipline (bug hunt CP-4): mu protects registry state only and is
// NEVER held while calling arbitrary backend callbacks (Supports/Name/
// Kind/Close). Execute paths register in-flight work after selection and
// Close waits for that work to drain before closing backends, so a
// backend selected just before Close is never executed after it closes.
type Registry struct {
	// Tracer, bila diisi, merekam satu span StageKernel per panggilan
	// Execute/ExecuteWithBackendPreference yang lolos validasi konteks.
	// Span menjadi anak dari trace context pada ctx pemanggil (misalnya span
	// prefill/decode generation), sehingga rantai tokenize -> prefill ->
	// kernel -> decode utuh dalam satu trace. Nil berarti tanpa overhead
	// telemetri dan perilaku dispatch persis seperti sebelumnya. Tracer
	// tidak pernah mengubah hasil eksekusi: kegagalan recorder ditelan oleh
	// observability.Tracer.
	Tracer *observability.Tracer

	mu      sync.RWMutex
	entries []registeredKernel
	// snapshot adalah salinan immutable entries yang diganti (copy-on-write)
	// setiap registrasi. Pembaca mengambil slice header di bawah RLock lalu
	// memanggil callback backend tanpa lock tanpa menyalin ulang per Execute.
	snapshot     []registeredKernel
	names        map[string]struct{}
	nextSeq      int
	closed       bool
	closeErr     error
	closeMu      sync.Mutex
	inflight     int
	inflightCond *sync.Cond
}

func NewRegistry() *Registry {
	r := &Registry{names: make(map[string]struct{})}
	r.inflightCond = sync.NewCond(&r.mu)
	return r
}

// ensureInflightCondLocked lazily initializes the drain condition for
// zero-value registries. Caller must hold mu (write lock).
func (r *Registry) ensureInflightCondLocked() {
	if r.inflightCond == nil {
		r.inflightCond = sync.NewCond(&r.mu)
	}
}

// beginInflight marks one registry-mediated execution as in flight. It
// fails if the registry started closing after selection, closing the
// select->execute window in which Close could free the backend first.
func (r *Registry) beginInflight() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInflightCondLocked()
	if r.closed {
		return fmt.Errorf("%w: compute registry is closed", errs.ErrInvalidState)
	}
	r.inflight++
	return nil
}

func (r *Registry) endInflight() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.inflight--
	if r.inflight == 0 && r.inflightCond != nil {
		r.inflightCond.Broadcast()
	}
}

func validKernelName(name string) bool {
	if name == "" || len(name) > 128 {
		return false
	}
	for _, r := range name {
		if r < 0x20 || r == 0x7f || unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

// Register adds a backend with automatic precedence after all existing
// entries (10, 20, 30, ...), preserving registration-order selection.
func (r *Registry) Register(backend Backend) error {
	if r == nil || nilInterface(backend) {
		return errs.ErrInvalidArgument
	}
	name := strings.TrimSpace(backend.Name())
	if name == "" || !backend.Kind().Valid() {
		return errs.ErrInvalidArgument
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	identity := KernelIdentity{Name: backend.Name(), Version: 1, Backend: backend.Kind()}
	return r.registerLocked(identity, backend, true)
}

// RegisterKernel adds a backend with an explicit stable identity and
// precedence. The identity name must equal backend.Name() and the identity
// backend kind must equal backend.Kind().
func (r *Registry) RegisterKernel(identity KernelIdentity, backend Backend) error {
	if r == nil || nilInterface(backend) {
		return errs.ErrInvalidArgument
	}
	if !validKernelName(identity.Name) {
		return fmt.Errorf("%w: kernel name %q is invalid", errs.ErrInvalidArgument, identity.Name)
	}
	if identity.Version < 1 {
		return fmt.Errorf("%w: kernel %s version %d must be >= 1", errs.ErrInvalidArgument, identity.Name, identity.Version)
	}
	if !identity.Backend.Valid() {
		return fmt.Errorf("%w: kernel %s backend kind %d is invalid", errs.ErrInvalidArgument, identity.Name, identity.Backend)
	}
	if identity.Precedence < 0 {
		return fmt.Errorf("%w: kernel %s precedence %d must not be negative", errs.ErrInvalidArgument, identity.Name, identity.Precedence)
	}
	if backend.Name() != identity.Name {
		return fmt.Errorf("%w: kernel identity name %q does not match backend name %q", errs.ErrInvalidArgument, identity.Name, backend.Name())
	}
	if backend.Kind() != identity.Backend {
		return fmt.Errorf("%w: kernel %s identity kind %v does not match backend kind %v", errs.ErrInvalidArgument, identity.Name, identity.Backend, backend.Kind())
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.registerLocked(identity, backend, false)
}

// registerLocked harus dipanggil dengan mu terkunci.
func (r *Registry) registerLocked(identity KernelIdentity, backend Backend, autoPrecedence bool) error {
	if r.closed {
		return fmt.Errorf("%w: compute registry is closed", errs.ErrInvalidState)
	}
	if r.names == nil {
		r.names = make(map[string]struct{})
	}
	if _, ok := r.names[identity.Name]; ok {
		return fmt.Errorf("%w: duplicate backend %q", errs.ErrInvalidState, identity.Name)
	}
	if autoPrecedence {
		maxPrecedence := 0
		for _, entry := range r.entries {
			if entry.identity.Precedence > maxPrecedence {
				maxPrecedence = entry.identity.Precedence
			}
		}
		identity.Precedence = maxPrecedence + 10
	}
	r.names[identity.Name] = struct{}{}
	r.entries = append(r.entries, registeredKernel{identity: identity, backend: backend, seq: r.nextSeq})
	r.nextSeq++
	sort.SliceStable(r.entries, func(i, j int) bool {
		return r.entries[i].identity.Precedence < r.entries[j].identity.Precedence
	})
	// Copy-on-write: pembaca lama tetap memakai snapshot lamanya.
	r.snapshot = append([]registeredKernel(nil), r.entries...)
	return nil
}

// Kernels mengembalikan identitas kernel terdaftar dalam urutan seleksi
// (precedence naik, lalu urutan pendaftaran).
func (r *Registry) Kernels() []KernelIdentity {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]KernelIdentity, 0, len(r.entries))
	for _, entry := range r.entries {
		out = append(out, entry.identity)
	}
	return out
}

// IdentityOf mengembalikan identitas kernel berdasarkan nama backend.
func (r *Registry) IdentityOf(name string) (KernelIdentity, bool) {
	if r == nil {
		return KernelIdentity{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	for _, entry := range r.entries {
		if entry.identity.Name == name {
			return entry.identity, true
		}
	}
	return KernelIdentity{}, false
}

func orderedByPreference(entries []registeredKernel, preferred BackendKind) []registeredKernel {
	if !preferred.Valid() {
		return entries
	}
	out := make([]registeredKernel, 0, len(entries))
	for _, entry := range entries {
		if entry.identity.Backend == preferred {
			out = append(out, entry)
		}
	}
	for _, entry := range entries {
		if entry.identity.Backend != preferred {
			out = append(out, entry)
		}
	}
	return out
}

// supportsReasoner is an optional interface backends may implement to report a
// human-readable reason why an invocation is or is not supported. Backends that
// do not implement it fall back to "supported"/"unsupported" from Supports().
type supportsReasoner interface {
	SupportsReason(KernelSpec, Invocation) (supported bool, reason string)
}

// backendSupportsReason reports whether backend supports the invocation and a
// descriptive reason. It prefers SupportsReason when the backend implements it,
// otherwise it delegates to Supports() with generic reason strings.
func backendSupportsReason(backend Backend, spec KernelSpec, call Invocation) (bool, string) {
	if sr, ok := backend.(supportsReasoner); ok {
		return sr.SupportsReason(spec, call)
	}
	supported := backend.Supports(spec, call)
	if supported {
		return true, "supported"
	}
	return false, "unsupported"
}

// fallbackReason builds a human-readable fallback explanation from the
// candidates that were considered before the selected (fallback) backend. The
// last candidate is the selected backend; earlier candidates failed.
func fallbackReason(candidates []DispatchCandidate) string {
	if len(candidates) < 2 {
		return "reference selected as only available backend"
	}
	reasons := make([]string, 0, len(candidates)-1)
	for _, c := range candidates[:len(candidates)-1] {
		reasons = append(reasons, c.Name+": "+c.Reason)
	}
	return strings.Join(reasons, "; ") + "; fell back to Reference"
}

func (r *Registry) Select(spec KernelSpec, call Invocation) (Backend, error) {
	return r.selectForExec(spec, call)
}

// Explain returns a structured, data-safe dispatch decision without executing.
// It never includes tensor values or input contents.
func (r *Registry) Explain(spec KernelSpec, call Invocation) (DispatchDecision, error) {
	_, decision, err := r.selectWithDecision(spec, call)
	return decision, err
}

// ExplainWithBackendPreference returns the dispatch decision that
// ExecuteWithBackendPreference would make for this concrete invocation,
// without executing. Preferred-kind backends are considered first.
func (r *Registry) ExplainWithBackendPreference(preferred BackendKind, spec KernelSpec, call Invocation) (DispatchDecision, error) {
	_, decision, err := r.selectOrdered(spec, call, true, preferred, true)
	return decision, err
}

func (r *Registry) selectWithDecision(spec KernelSpec, call Invocation) (Backend, DispatchDecision, error) {
	return r.selectOrdered(spec, call, false, BackendInvalid, true)
}

// selectForExec memilih backend tanpa membangun DispatchDecision: jalur
// Execute tidak memakai kandidat/alasan, jadi tidak ada append per backend.
func (r *Registry) selectForExec(spec KernelSpec, call Invocation) (Backend, error) {
	backend, _, err := r.selectOrdered(spec, call, false, BackendInvalid, false)
	return backend, err
}

func (r *Registry) selectOrdered(spec KernelSpec, call Invocation, usePreference bool, preferred BackendKind, collect bool) (Backend, DispatchDecision, error) {
	decision := DispatchDecision{Operation: spec.Operation, DType: spec.DType, Layout: spec.Layout}
	if r == nil {
		return nil, decision, errs.ErrInvalidArgument
	}
	if err := spec.Validate(); err != nil {
		return nil, decision, err
	}
	if err := call.Validate(); err != nil {
		return nil, decision, err
	}
	// Snapshot immutable di bawah lock, lalu panggil callback backend
	// (Name/Kind/Supports) TANPA memegang lock: backend yang memanggil
	// balik registry dari Supports tidak lagi deadlock.
	r.mu.RLock()
	if r.closed {
		r.mu.RUnlock()
		return nil, decision, fmt.Errorf("%w: compute registry is closed", errs.ErrInvalidState)
	}
	entries := r.snapshot
	r.mu.RUnlock()
	if usePreference {
		entries = orderedByPreference(entries, preferred)
	}
	for _, entry := range entries {
		backend := entry.backend
		supported, reason := backendSupportsReason(backend, spec, call)
		if supported {
			if collect {
				candidate := DispatchCandidate{Name: backend.Name(), Kind: backend.Kind(), Supported: true, Reason: reason}
				decision.Candidates = append(decision.Candidates, candidate)
				decision.Selected = backend.Name()
				decision.Kind = backend.Kind()
				decision.Fallback = backend.Kind() == BackendReference && len(decision.Candidates) > 1
				if decision.Fallback {
					decision.FallbackReason = fallbackReason(decision.Candidates)
				}
			}
			return backend, decision, nil
		}
		if collect {
			decision.Candidates = append(decision.Candidates, DispatchCandidate{Name: backend.Name(), Kind: backend.Kind(), Reason: reason})
		}
	}
	return nil, decision, fmt.Errorf("%w: no backend supports %q", errs.ErrUnsupportedBackend, spec.Operation)
}

func (r *Registry) Execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	if nilInterface(ctx) {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.Tracer == nil {
		return r.execute(ctx, spec, call)
	}
	ctx, span := r.Tracer.Start(ctx, observability.StageKernel)
	err := r.execute(ctx, spec, call)
	span.End(err)
	return err
}

func (r *Registry) execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	backend, err := r.Select(spec, call)
	if err != nil {
		return err
	}
	if err := r.beginInflight(); err != nil {
		return err
	}
	defer r.endInflight()
	return Run(ctx, backend, spec, call)
}

// ExecuteWithBackendPreference mengeksekusi dengan backend berkind pilihan
// pemanggil dicoba lebih dulu (dalam urutan precedence), lalu backend lain
// dalam urutan precedence. Ini menyelaraskan eksekusi compiled dengan
// preferensi selector plan sambil tetap jatuh ke backend yang benar-benar
// mendukung invokasi konkret.
func (r *Registry) ExecuteWithBackendPreference(ctx context.Context, preferred BackendKind, spec KernelSpec, call Invocation) error {
	if nilInterface(ctx) {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.Tracer == nil {
		return r.executeWithBackendPreference(ctx, preferred, spec, call)
	}
	ctx, span := r.Tracer.Start(ctx, observability.StageKernel)
	err := r.executeWithBackendPreference(ctx, preferred, spec, call)
	span.End(err)
	return err
}

func (r *Registry) executeWithBackendPreference(ctx context.Context, preferred BackendKind, spec KernelSpec, call Invocation) error {
	backend, _, err := r.selectOrdered(spec, call, true, preferred, false)
	if err != nil {
		return err
	}
	if err := r.beginInflight(); err != nil {
		return err
	}
	defer r.endInflight()
	return Run(ctx, backend, spec, call)
}
