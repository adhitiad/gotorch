package observability

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Stage adalah tahap jalur request yang akan diinstrumentasi pada
// T21.2. Himpunan ini tertutup dan stabil: nilai tidak pernah diganti,
// hanya boleh ditambah sebagai konstanta baru.
type Stage string

const (
	StageModelResolve  Stage = "model.resolve"
	StageModelLoad     Stage = "model.load"
	StageTokenize      Stage = "tokenize"
	StagePrefill       Stage = "prefill"
	StageDecode        Stage = "decode"
	StageRetrieval     Stage = "retrieval"
	StageToolExecution Stage = "tool.execute"
	StageGatewayRoute  Stage = "gateway.route"
	StageWorkerRPC     Stage = "worker.rpc"
	StageWorkflowNode  Stage = "workflow.node"
	// StageKernel, StageTransfer, dan StageResponse melengkapi jalur request
	// serving (T9.7): satu panggilan eksekusi kernel backend, transfer
	// payload melintasi batas layanan (baca body request di serving; transfer
	// host-device tidak ada pada jalur CPU dan tidak diklaim), dan pembuatan
	// respons HTTP di layer serving.
	StageKernel   Stage = "kernel"
	StageTransfer Stage = "transfer"
	StageResponse Stage = "response"
)

// Valid melaporkan stage termasuk himpunan tertutup di atas.
func (s Stage) Valid() bool {
	switch s {
	case StageModelResolve, StageModelLoad, StageTokenize, StagePrefill, StageDecode,
		StageRetrieval, StageToolExecution, StageGatewayRoute, StageWorkerRPC, StageWorkflowNode,
		StageKernel, StageTransfer, StageResponse:
		return true
	default:
		return false
	}
}

// AllStages mengembalikan salinan himpunan stage tertutup dalam urutan
// deklarasi. Urutan ini adalah urutan jalur request yang wajar, bukan
// jaminan urutan eksekusi aktual.
func AllStages() []Stage {
	return []Stage{
		StageModelResolve, StageModelLoad, StageTokenize, StagePrefill, StageDecode,
		StageRetrieval, StageToolExecution, StageGatewayRoute, StageWorkerRPC, StageWorkflowNode,
		StageKernel, StageTransfer, StageResponse,
	}
}

// String mengembalikan nilai stage; nilai yang tidak dikenal dilaporkan
// sebagai "unknown" agar teks tak dikenal tidak lolos ke log.
func (s Stage) String() string {
	if s.Valid() {
		return string(s)
	}
	return "unknown"
}

// Phase adalah fase lifecycle satu stage, selaras dengan fase trace
// workflow yang sudah ada (start/finish/error/paused/skipped/cancelled).
type Phase string

const (
	PhaseStart     Phase = "start"
	PhaseFinish    Phase = "finish"
	PhaseError     Phase = "error"
	PhaseCancelled Phase = "cancelled"
	PhasePaused    Phase = "paused"
	PhaseSkipped   Phase = "skipped"
)

// Valid melaporkan phase termasuk himpunan tertutup di atas.
func (p Phase) Valid() bool {
	switch p {
	case PhaseStart, PhaseFinish, PhaseError, PhaseCancelled, PhasePaused, PhaseSkipped:
		return true
	default:
		return false
	}
}

// String mengembalikan nilai phase; nilai yang tidak dikenal dilaporkan
// sebagai "unknown".
func (p Phase) String() string {
	if p.Valid() {
		return string(p)
	}
	return "unknown"
}

// Event adalah satu catatan lifecycle bebas payload pada batas stage.
// Strukturnya sengaja tidak memiliki field teks bebas: tidak ada tempat
// untuk prompt, dokumen, output, argumen tool, secret, atau teks error
// mentah, sehingga event aman dicatat/di-forward apa adanya setelah
// Validate lolos. Durasi dan pengukuran per-stage adalah milik span
// tracing T21.2, bukan field event T21.0.
type Event struct {
	Time          time.Time     `json:"time"`
	Stage         Stage         `json:"stage"`
	Phase         Phase         `json:"phase"`
	Correlation   Correlation   `json:"correlation"`
	Trace         TraceContext  `json:"trace,omitempty"`
	ErrorCategory ErrorCategory `json:"error_category,omitempty"`
}

// Validate memeriksa event siap dicatat: stage/phase dikenal, waktu terisi,
// korelasi dan trace context valid, serta kategori error konsisten dengan
// phase (error wajib berkategori selain none; phase lain wajib none/kosong).
func (e Event) Validate() error {
	if !e.Stage.Valid() {
		return fmt.Errorf("%w: unknown observability stage", errs.ErrInvalidArgument)
	}
	if !e.Phase.Valid() {
		return fmt.Errorf("%w: unknown observability phase", errs.ErrInvalidArgument)
	}
	if e.Time.IsZero() {
		return fmt.Errorf("%w: observability event time is required", errs.ErrInvalidArgument)
	}
	if err := e.Correlation.Validate(); err != nil {
		return err
	}
	if err := e.Trace.Validate(); err != nil {
		return err
	}
	if e.Phase == PhaseError {
		if e.ErrorCategory == ErrorCategoryNone || e.ErrorCategory == "" || !e.ErrorCategory.Valid() {
			return fmt.Errorf("%w: error observability event requires a classified error category", errs.ErrInvalidArgument)
		}
	} else if e.ErrorCategory != "" && e.ErrorCategory != ErrorCategoryNone {
		return fmt.Errorf("%w: non-error observability event must not carry an error category", errs.ErrInvalidArgument)
	}
	return nil
}
