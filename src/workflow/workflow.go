// Package workflow menyediakan definisi graf workflow bertipe yang
// immutable, validasi DAG yang deterministik, dan engine eksekusi lokal
// in-process dengan budget per-run. Engine tidak memiliki parser model,
// kernel, atau transport jaringan; eksekusi model, retrieval, dan tool
// dilakukan lewat handler yang diberikan aplikasi pada setiap node.
package workflow

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// NodeKind mengidentifikasi jenis node dalam graf workflow. Himpunan ini
// tertutup: kind di luar daftar ini ditolak validasi.
type NodeKind string

const (
	NodeModel      NodeKind = "model"
	NodeRetrieval  NodeKind = "retrieval"
	NodeTool       NodeKind = "tool"
	NodeTransform  NodeKind = "transform"
	NodeCondition  NodeKind = "condition"
	NodeValidation NodeKind = "validation"
	NodeResponse   NodeKind = "response"
)

// Validate memeriksa apakah kind termasuk himpunan tertutup.
func (k NodeKind) Validate() error {
	switch k {
	case NodeModel, NodeRetrieval, NodeTool, NodeTransform, NodeCondition, NodeValidation, NodeResponse:
		return nil
	default:
		return fmt.Errorf("%w: unknown node kind %q", errs.ErrInvalidArgument, k)
	}
}

// NodeInput adalah input yang diterima handler satu node.
type NodeInput struct {
	// WorkflowInput adalah input run yang diberikan pemanggil Run.
	WorkflowInput any
	// Inputs memetakan ID node dependensi ke outputnya. Dependensi yang
	// dilewati (skipped) hadir dengan nilai nil.
	Inputs map[string]any
	// Previous adalah output iterasi sebelumnya untuk node dengan Repeat;
	// nil pada iterasi pertama.
	Previous any
	// Iteration adalah indeks iterasi berbasis nol untuk node Repeat.
	Iteration int
}

// NodeFunc mengeksekusi satu node. Handler wajib menghormati ctx.
type NodeFunc func(ctx context.Context, in NodeInput) (any, error)

// ModelResult adalah output node model yang membawa pemakaian token.
// Engine melepas Value ke node hilir dan menambahkan Tokens ke budget run.
type ModelResult struct {
	Value  any
	Tokens int64
}

// RepeatSpec membatasi pengulangan satu node sampai Count kali secara
// berurutan. Setiap iterasi dihitung sebagai satu step terhadap budget.
type RepeatSpec struct {
	Count int
}

// Node adalah satu simpul graf workflow.
//
// InputType dan OutputType adalah nama tipe logis (mis. "text", "bool",
// "json") yang dibandingkan antar-sisi edge saat validasi bila keduanya
// diisi. When, bila diisi, menamai node condition yang harus ada di
// DependsOn; node hanya jalan bila output condition tersebut sama dengan
// *WhenValue, selain itu node dilewati (skipped) tanpa menjalankan handler.
// IdempotencyKey, bila diisi (hanya untuk node tool), menandai operasi
// berside-effect yang tidak boleh diulang setelah commit; engine mencatat
// efek commit per iterasi ke checkpoint dan melewati iterasi yang key-nya
// sudah tercatat di registry efek pada resume.
type Node struct {
	ID             string
	Kind           NodeKind
	Version        string
	DependsOn      []string
	InputType      string
	OutputType     string
	When           string
	WhenValue      *bool
	Repeat         *RepeatSpec
	IdempotencyKey string
	Handler        NodeFunc
}

// Definition adalah definisi workflow immutable. Gunakan Clone sebelum
// memodifikasi salinan; Engine memvalidasi definisi pada setiap Run.
type Definition struct {
	Name       string
	Version    string
	InputType  string
	OutputType string
	Nodes      []Node
}

// Clone mengembalikan salinan dalam definisi; handler diteruskan apa adanya.
func (d *Definition) Clone() *Definition {
	if d == nil {
		return nil
	}
	out := &Definition{
		Name:       d.Name,
		Version:    d.Version,
		InputType:  d.InputType,
		OutputType: d.OutputType,
		Nodes:      make([]Node, len(d.Nodes)),
	}
	for i, n := range d.Nodes {
		cp := n
		cp.DependsOn = append([]string(nil), n.DependsOn...)
		if n.WhenValue != nil {
			v := *n.WhenValue
			cp.WhenValue = &v
		}
		if n.Repeat != nil {
			r := *n.Repeat
			cp.Repeat = &r
		}
		out.Nodes[i] = cp
	}
	return out
}

func (n Node) cloneDependsOn() []string { return n.DependsOn }

// Budget adalah batas sumber daya satu run. Nilai nol berarti tanpa batas
// pada dimensi tersebut, kecuali MaxConcurrent yang nol berarti sekuensial
// deterministik (1). Budget yang terlampaui menghentikan run dengan error
// yang membungkus errs.ErrResourceExhausted.
type Budget struct {
	MaxSteps       int64
	MaxModelCalls  int64
	MaxTokens      int64
	MaxElapsed     time.Duration
	MaxConcurrent  int64
	MaxOutputBytes int64
}

// Validate memeriksa nilai budget tidak negatif.
func (b Budget) Validate() error {
	if b.MaxSteps < 0 || b.MaxModelCalls < 0 || b.MaxTokens < 0 || b.MaxConcurrent < 0 || b.MaxOutputBytes < 0 {
		return fmt.Errorf("%w: workflow budget values must be non-negative", errs.ErrInvalidArgument)
	}
	if b.MaxElapsed < 0 {
		return fmt.Errorf("%w: workflow budget elapsed must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

func (b Budget) maxConcurrent() int64 {
	if b.MaxConcurrent <= 0 {
		return 1
	}
	return b.MaxConcurrent
}

// RunOptions mengontrol satu eksekusi workflow.
type RunOptions struct {
	// ID adalah run ID eksplisit. Kosong berarti engine membuatkan
	// ID deterministik urut per engine ("run-1", "run-2", ...). Pada
	// Resume, ID diabaikan dan run ID diambil dari state.
	ID string
	// TenantID mengikat run/state ke tenant aplikasi. Pada Resume,
	// TenantID yang tidak cocok dengan state ditolak (isolasi tenant).
	TenantID string
	// Budget membatasi sumber daya run ini. Pada Resume, counter yang
	// sudah tercatat di state dihitung terhadap budget segmen ini.
	Budget Budget
	// PauseAfterSteps > 0 menghentikan run di batas node setelah sejumlah
	// step pada segmen ini selesai, dengan status paused dan checkpoint
	// state yang dapat di-resume lewat Engine.Resume. Nol berarti tanpa pause.
	PauseAfterSteps int64
	// CheckpointStore, bila diisi, menerima checkpoint saat pause/gagal dan
	// checkpoint run yang selesai dihapus darinya.
	CheckpointStore CheckpointStore
	// Effects, bila diisi, menahan registry idempotency efek tool yang
	// sudah commit; pada Resume registry dipulihkan dari state.
	Effects *EffectRegistry
	// OnEvent, bila diisi, dipanggil untuk setiap trace event secara
	// sinkron dari goroutine yang menjalankan node. Pada mode paralel,
	// urutan pemanggilan callback dapat berbeda dari nomor urut event;
	// Run.Trace selalu terurut menurut Seq. Callback harus ringan dan
	// tidak memblokir.
	OnEvent func(TraceEvent)
}

// RunStatus adalah status siklus hidup satu run.
type RunStatus string

const (
	RunPending   RunStatus = "pending"
	RunRunning   RunStatus = "running"
	RunPaused    RunStatus = "paused"
	RunCompleted RunStatus = "completed"
	RunFailed    RunStatus = "failed"
	RunCancelled RunStatus = "cancelled"
)

// TracePhase adalah fase event trace.
type TracePhase string

const (
	TraceStart   TracePhase = "start"
	TraceFinish  TracePhase = "finish"
	TraceSkipped TracePhase = "skipped"
	TraceError   TracePhase = "error"
	// TracePaused menandai akhir segmen run yang di-pause di batas node.
	TracePaused TracePhase = "paused"
	// TraceTerminal menandai status akhir run (completed/failed/cancelled).
	TraceTerminal TracePhase = "terminal"
)

// Kategori event trace.
const (
	EventCategoryNode     = "node"
	EventCategoryBudget   = "budget"
	EventCategoryTerminal = "terminal"
)

// TraceEvent adalah satu peristiwa eksekusi node. Event tidak pernah
// membawa teks prompt, input, output, atau argumen tool — hanya ID,
// fase, kategori, dan alasan terstruktur — sehingga aman untuk log.
type TraceEvent struct {
	Seq       int64      `json:"seq"`
	RunID     string     `json:"run_id"`
	NodeID    string     `json:"node_id,omitempty"`
	Kind      NodeKind   `json:"kind,omitempty"`
	Phase     TracePhase `json:"phase"`
	Step      int64      `json:"step"`
	Iteration int        `json:"iteration"`
	// Category adalah "node", "budget", atau "terminal".
	Category string `json:"category,omitempty"`
	// Reason mengisi sebab khusus kategori: "budget_exceeded" untuk
	// penolakan budget, atau status akhir run untuk event terminal.
	Reason string `json:"reason,omitempty"`
}

// Run adalah hasil dan ringkasan satu eksekusi workflow.
type Run struct {
	ID                string
	DefinitionName    string
	DefinitionVersion string
	Status            RunStatus
	StepsExecuted     int64
	ModelCalls        int64
	TokensUsed        int64
	OutputBytes       int64
	// Result adalah output node sink tunggal, atau map nodeID->output
	// bila terdapat lebih dari satu sink. Node yang dilewati bernilai nil.
	Result any
	Trace  []TraceEvent
}

// RunError adalah error terstruktur dari kegagalan satu node atau budget.
// Unwrap mengembalikan error penyebab sehingga errors.Is/As tetap bekerja.
type RunError struct {
	NodeID string
	Step   int64
	Err    error
}

func (e *RunError) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.NodeID != "" {
		return fmt.Sprintf("workflow node %q step %d: %v", e.NodeID, e.Step, e.Err)
	}
	return fmt.Sprintf("workflow run step %d: %v", e.Step, e.Err)
}

// Unwrap mengembalikan error penyebab.
func (e *RunError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// TransformFunc menyesuaikan fungsi transformasi sederhana menjadi NodeFunc.
func TransformFunc(fn func(input NodeInput) (any, error)) NodeFunc {
	return func(ctx context.Context, in NodeInput) (any, error) {
		if ctx == nil {
			return nil, errs.ErrInvalidArgument
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if fn == nil {
			return nil, fmt.Errorf("%w: transform function is nil", errs.ErrInvalidArgument)
		}
		return fn(in)
	}
}

// ConditionFunc menyesuaikan fungsi kondisi menjadi NodeFunc penghasil bool.
func ConditionFunc(fn func(in NodeInput) (bool, error)) NodeFunc {
	return func(ctx context.Context, in NodeInput) (any, error) {
		if ctx == nil {
			return nil, errs.ErrInvalidArgument
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if fn == nil {
			return nil, fmt.Errorf("%w: condition function is nil", errs.ErrInvalidArgument)
		}
		return fn(in)
	}
}

// ResponseHandler adalah handler assembly respons default: satu input
// dependensi diteruskan apa adanya; banyak input dikembalikan sebagai map.
func ResponseHandler(ctx context.Context, in NodeInput) (any, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(in.Inputs) == 0 {
		return in.WorkflowInput, nil
	}
	if len(in.Inputs) == 1 {
		for _, v := range in.Inputs {
			return v, nil
		}
	}
	out := make(map[string]any, len(in.Inputs))
	for k, v := range in.Inputs {
		out[k] = v
	}
	return out, nil
}

func nonEmptyTrimmed(s string) bool { return strings.TrimSpace(s) != "" }
