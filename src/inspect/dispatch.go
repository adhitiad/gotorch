package inspect

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

// MaxDispatchProbes membatasi jumlah kueri per snapshot agar keluaran tetap
// deterministik dan murah.
const (
	MaxDispatchProbes        = 16
	maxDispatchOperationSize = 128
)

// DispatchRequest adalah satu kueri kompatibilitas operasi/dtype/layout.
// Tidak ada shape, nilai tensor, atau bobot model: coverage matrix CPU
// dideklarasikan pada level operasi/dtype/layout, bukan shape.
type DispatchRequest struct {
	Operation string        `json:"operation"`
	DType     dtype.DType   `json:"dtype"`
	Layout    tensor.Layout `json:"layout"`
}

// Validate memeriksa metadata kueri.
func (r DispatchRequest) Validate() error {
	if r.Operation == "" {
		return fmt.Errorf("%w: dispatch operation is required", errs.ErrInvalidArgument)
	}
	if len(r.Operation) > maxDispatchOperationSize {
		return fmt.Errorf("%w: dispatch operation exceeds %d bytes", errs.ErrInvalidArgument, maxDispatchOperationSize)
	}
	for _, character := range r.Operation {
		if character < 0x20 || character == 0x7f {
			return fmt.Errorf("%w: dispatch operation contains a control character", errs.ErrInvalidArgument)
		}
	}
	if !r.DType.Valid() {
		return fmt.Errorf("%w: dispatch dtype %q", errs.ErrUnsupportedDType, r.DType)
	}
	if !r.Layout.Valid() {
		return fmt.Errorf("%w: dispatch layout", errs.ErrInvalidLayout)
	}
	return nil
}

// DispatchConfig mengonfigurasi satu snapshot dispatch. Preference kosong
// (BackendInvalid) memakai urutan registrasi registry, yaitu precedence
// backend yang terdaftar.
type DispatchConfig struct {
	Requests   []DispatchRequest
	Preference compute.BackendKind
}

// Validate memeriksa preferensi dan seluruh kueri.
func (c DispatchConfig) Validate() error {
	if c.Preference != compute.BackendInvalid && !c.Preference.Valid() {
		return fmt.Errorf("%w: dispatch preference %d", errs.ErrInvalidArgument, c.Preference)
	}
	if len(c.Requests) == 0 {
		return fmt.Errorf("%w: at least one dispatch request is required", errs.ErrInvalidArgument)
	}
	if len(c.Requests) > MaxDispatchProbes {
		return fmt.Errorf("%w: dispatch request count exceeds %d", errs.ErrInvalidArgument, MaxDispatchProbes)
	}
	for index, request := range c.Requests {
		if err := request.Validate(); err != nil {
			return fmt.Errorf("dispatch request %d: %w", index, err)
		}
	}
	return nil
}

// DispatchBackend merangkum satu backend terdaftar untuk satu kueri:
// status coverage yang dideklarasikan matrix CPU, apakah entri dideklarasikan
// eksplisit, dan apakah backend dipilih untuk kueri ini.
type DispatchBackend struct {
	Name           string `json:"name"`
	Kind           string `json:"kind"`
	Precedence     int    `json:"precedence"`
	Coverage       string `json:"coverage"`
	CoverageReason string `json:"coverage_reason,omitempty"`
	Declared       bool   `json:"declared"`
	Eligible       bool   `json:"eligible"`
	Selected       bool   `json:"selected"`
}

// DispatchProblem adalah diagnostik terstruktur untuk satu kueri yang tidak
// dapat dipetakan ke backend terdaftar mana pun. Field operation/dtype/layout
// membuat masalah dapat dikorelasikan tanpa bergantung pada string pesan.
type DispatchProblem struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	Operation string `json:"operation"`
	DType     string `json:"dtype"`
	Layout    string `json:"layout"`
	Backend   string `json:"backend,omitempty"`
}

// DispatchProbe adalah hasil satu kueri. Selected kosong berarti tidak ada
// backend terdaftar yang mendeklarasikan dukungan; Problems menjelaskan
// penyebabnya.
type DispatchProbe struct {
	Operation    string            `json:"operation"`
	DType        string            `json:"dtype"`
	Layout       string            `json:"layout"`
	Selected     string            `json:"selected,omitempty"`
	SelectedKind string            `json:"selected_kind,omitempty"`
	Fallback     bool              `json:"fallback"`
	Backends     []DispatchBackend `json:"backends"`
	Problems     []DispatchProblem `json:"problems"`
}

// DispatchSnapshot adalah snapshot kompatibilitas backend/runtime untuk
// sejumlah kueri. Snapshot melaporkan coverage yang dideklarasikan dan
// backend yang terdaftar pada biner yang berjalan; snapshot tidak
// mengeksekusi kernel, tidak mengalokasikan payload tensor, dan bukan bukti
// dukungan hardware. Keputusan dispatch konkret per shape tetap milik
// compute.Registry.Explain dan compiler.ExecutionPlan.Explain.
type DispatchSnapshot struct {
	Preference    string                `json:"preference,omitempty"`
	Backends      []BackendSnapshot     `json:"backends"`
	Compatibility interop.MatrixSummary `json:"compatibility"`
	Probes        []DispatchProbe       `json:"probes"`
	Problems      []DispatchProblem     `json:"problems"`
}

// Dispatch menjelaskan kompatibilitas backend untuk setiap kueri tanpa
// mengeksekusi kernel. Kueri yang tidak didukung tetap menghasilkan data
// dengan Problems terstruktur; error hanya dikembalikan untuk konfigurasi
// kueri yang tidak valid.
func Dispatch(config DispatchConfig) (DispatchSnapshot, error) {
	if err := config.Validate(); err != nil {
		return DispatchSnapshot{}, err
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		return DispatchSnapshot{}, fmt.Errorf("dispatch registry: %w", err)
	}
	defer registry.Close()

	coverage := compute.DefaultCPUCoverage()
	kernels := orderedDispatchKernels(registry.Kernels(), config.Preference)
	snapshot := DispatchSnapshot{
		Backends:      make([]BackendSnapshot, 0, len(kernels)),
		Compatibility: interop.Summary(),
		Probes:        make([]DispatchProbe, 0, len(config.Requests)),
		Problems:      []DispatchProblem{},
	}
	if config.Preference.Valid() {
		snapshot.Preference = backendKindName(config.Preference)
	}
	for _, kernel := range kernels {
		snapshot.Backends = append(snapshot.Backends, BackendSnapshot{
			Name:       kernel.Name,
			Kind:       backendKindName(kernel.Backend),
			Precedence: kernel.Precedence,
		})
	}
	for _, request := range config.Requests {
		probe := probeDispatch(coverage, kernels, request)
		snapshot.Probes = append(snapshot.Probes, probe)
		snapshot.Problems = append(snapshot.Problems, probe.Problems...)
	}
	sortDispatchProblems(snapshot.Problems)
	return snapshot, nil
}

// orderedDispatchKernels menyalin identitas kernel dengan kind pilihan
// dipindah ke depan, meniru urutan selection registry tanpa mengeksekusi
// backend.
func orderedDispatchKernels(kernels []compute.KernelIdentity, preferred compute.BackendKind) []compute.KernelIdentity {
	ordered := append([]compute.KernelIdentity(nil), kernels...)
	if !preferred.Valid() {
		return ordered
	}
	next := 0
	for _, kernel := range kernels {
		if kernel.Backend != preferred {
			continue
		}
		ordered[next] = kernel
		next++
	}
	for _, kernel := range kernels {
		if kernel.Backend == preferred {
			continue
		}
		ordered[next] = kernel
		next++
	}
	return ordered
}

func probeDispatch(coverage *compute.CoverageMatrixCPU, kernels []compute.KernelIdentity, request DispatchRequest) DispatchProbe {
	probe := DispatchProbe{
		Operation: request.Operation,
		DType:     request.DType.String(),
		Layout:    request.Layout.String(),
		Backends:  make([]DispatchBackend, 0, len(kernels)),
		Problems:  []DispatchProblem{},
	}
	skipped := 0
	for _, kernel := range kernels {
		backend := DispatchBackend{
			Name:       kernel.Name,
			Kind:       backendKindName(kernel.Backend),
			Precedence: kernel.Precedence,
			Coverage:   compute.CoverageCPUUnsupported.String(),
		}
		if entry, ok := coverage.Lookup(request.Operation, request.DType, request.Layout, kernel.Backend); ok {
			backend.Declared = true
			backend.Coverage = entry.Status.String()
			backend.CoverageReason = entry.Reason
			backend.Eligible = dispatchCoverageEligible(entry.Status)
		}
		if probe.Selected == "" && backend.Eligible {
			backend.Selected = true
			probe.Selected = kernel.Name
			probe.SelectedKind = backend.Kind
			probe.Fallback = kernel.Backend == compute.BackendReference && skipped > 0
		} else if !backend.Eligible {
			skipped++
		}
		probe.Backends = append(probe.Backends, backend)
	}
	if probe.Selected == "" {
		probe.Problems = append(probe.Problems, classifyDispatchProblem(coverage, request))
	}
	return probe
}

func dispatchCoverageEligible(status compute.CoverageStatusCPU) bool {
	switch status {
	case compute.CoverageCPUReference, compute.CoverageCPUExperimental, compute.CoverageCPUParityVerified:
		return true
	default:
		return false
	}
}

// classifyDispatchProblem memetakan kueri yang tidak terpilih ke kode
// diagnostik yang stabil. Klasifikasi memakai deklarasi coverage, bukan
// pesan error internal.
func classifyDispatchProblem(coverage *compute.CoverageMatrixCPU, request DispatchRequest) DispatchProblem {
	operationKnown := false
	dtypeKnown := false
	layoutKnown := false
	for _, entry := range coverage.Entries() {
		if entry.Operation != request.Operation {
			continue
		}
		operationKnown = true
		if entry.DType != request.DType {
			continue
		}
		dtypeKnown = true
		if entry.Layout == request.Layout {
			layoutKnown = true
		}
	}
	code := ProblemUnsupportedBackend
	message := fmt.Sprintf("no registered backend declares support for %q %s %s", request.Operation, request.DType, request.Layout)
	switch {
	case !operationKnown:
		code = ProblemUnsupportedOperation
		message = fmt.Sprintf("operation %q is not declared in the CPU coverage matrix", request.Operation)
	case !dtypeKnown:
		code = ProblemUnsupportedDType
		message = fmt.Sprintf("operation %q is not declared for dtype %s", request.Operation, request.DType)
	case !layoutKnown:
		code = ProblemUnsupportedLayout
		message = fmt.Sprintf("operation %q %s is not declared for layout %s", request.Operation, request.DType, request.Layout)
	}
	return DispatchProblem{
		Code:      code,
		Message:   message,
		Operation: request.Operation,
		DType:     request.DType.String(),
		Layout:    request.Layout.String(),
	}
}

func sortDispatchProblems(problems []DispatchProblem) {
	sort.Slice(problems, func(i, j int) bool {
		return dispatchProblemLess(problems[i], problems[j])
	})
}

func dispatchProblemLess(left, right DispatchProblem) bool {
	if left.Code != right.Code {
		return left.Code < right.Code
	}
	if left.Operation != right.Operation {
		return left.Operation < right.Operation
	}
	if left.DType != right.DType {
		return left.DType < right.DType
	}
	return left.Layout < right.Layout
}
