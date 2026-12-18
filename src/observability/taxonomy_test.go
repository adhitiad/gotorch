package observability

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

func TestClassify(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want ErrorCategory
	}{
		{"nil", nil, ErrorCategoryNone},
		{"canceled", fmt.Errorf("stage: %w", context.Canceled), ErrorCategoryCancelled},
		{"deadline", fmt.Errorf("stage: %w", context.DeadlineExceeded), ErrorCategoryDeadlineExceeded},
		{"memory limit", fmt.Errorf("reserve: %w", memory.ErrMemoryLimit), ErrorCategoryResourceExhausted},
		{"resource", errs.ErrResourceExhausted, ErrorCategoryResourceExhausted},
		{"unsupported backend", errs.ErrUnsupportedBackend, ErrorCategoryUnsupported},
		{"unsupported arch", errs.ErrUnsupportedArchitecture, ErrorCategoryUnsupported},
		{"invalid state", errs.ErrInvalidState, ErrorCategoryInvalidState},
		{"storage released", errs.ErrStorageReleased, ErrorCategoryInvalidState},
		{"pool closed", memory.ErrPoolClosed, ErrorCategoryInvalidState},
		{"node not found", errs.ErrNodeNotFound, ErrorCategoryNotFound},
		{"workspace missing", memory.ErrWorkspaceMissing, ErrorCategoryNotFound},
		{"duplicate node", errs.ErrDuplicateNodeID, ErrorCategoryConflict},
		{"workspace duplicate", memory.ErrWorkspaceDuplicate, ErrorCategoryConflict},
		{"invalid argument", errs.ErrInvalidArgument, ErrorCategoryInvalidArgument},
		{"invalid shape", errs.ErrInvalidShape, ErrorCategoryInvalidArgument},
		{"invalid distributed id", errs.ErrInvalidDistributedID, ErrorCategoryInvalidArgument},
		{"internal", errs.ErrInternal, ErrorCategoryInternal},
		{"tak dikenal", errors.New("boom"), ErrorCategoryInternal},
	}
	for _, tc := range cases {
		if got := Classify(tc.err); got != tc.want {
			t.Fatalf("%s: Classify=%q want %q", tc.name, got, tc.want)
		}
	}
	// Presedensi: cancellation menang atas invalid_argument bila keduanya
	// terbungkus, sesuai urutan terdokumentasi.
	both := fmt.Errorf("%w: %w", errs.ErrInvalidArgument, context.Canceled)
	if got := Classify(both); got != ErrorCategoryCancelled {
		t.Fatalf("presedensi=%q want cancelled", got)
	}
}

func TestErrorCategoryClosedSet(t *testing.T) {
	for _, c := range []ErrorCategory{
		ErrorCategoryNone, ErrorCategoryInvalidArgument, ErrorCategoryInvalidState,
		ErrorCategoryUnsupported, ErrorCategoryNotFound, ErrorCategoryUnauthorized,
		ErrorCategoryConflict, ErrorCategoryResourceExhausted, ErrorCategoryCancelled,
		ErrorCategoryDeadlineExceeded, ErrorCategoryUnavailable, ErrorCategoryInternal,
	} {
		if !c.Valid() {
			t.Fatalf("%q harus termasuk himpunan tertutup", c)
		}
	}
	if ErrorCategory("prompt-secret").Valid() || ErrorCategory("prompt-secret").String() != "unknown" {
		t.Fatal("kategori asing harus tidak valid dan dilaporkan unknown")
	}
	if ErrorCategoryInvalidArgument.String() != "invalid_argument" {
		t.Fatal("nilai kategori harus stabil snake_case")
	}
}

func TestAllStagesClosedSet(t *testing.T) {
	want := []Stage{
		StageModelResolve, StageModelLoad, StageTokenize, StagePrefill, StageDecode,
		StageRetrieval, StageToolExecution, StageGatewayRoute, StageWorkerRPC, StageWorkflowNode,
		StageKernel, StageTransfer, StageResponse,
	}
	got := AllStages()
	if len(got) != len(want) {
		t.Fatalf("AllStages=%v want %d stage", got, len(want))
	}
	seen := map[Stage]bool{}
	for i, s := range got {
		if s != want[i] || !s.Valid() || seen[s] {
			t.Fatalf("stage[%d]=%q tidak sesuai himpunan tertutup", i, s)
		}
		seen[s] = true
	}
	// Mutasi salinan hasil tidak boleh mengubah himpunan.
	got[0] = Stage("lain")
	if AllStages()[0] == Stage("lain") {
		t.Fatal("AllStages harus mengembalikan salinan")
	}
	if Stage("prompt-secret").String() != "unknown" {
		t.Fatal("stage asing harus dilaporkan unknown")
	}
}

func TestEventValidate(t *testing.T) {
	now := time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)
	base := Event{
		Time:  now,
		Stage: StageGatewayRoute,
		Phase: PhaseStart,
		Correlation: Correlation{
			CorrelationID: "0123456789abcdef0123456789abcdef",
			RequestID:     "req-1",
			TenantID:      "tenant-a",
			WorkerID:      "worker-1",
		},
		Trace: fixedTrace(),
	}
	if err := base.Validate(); err != nil {
		t.Fatalf("event valid ditolak: %v", err)
	}
	errEvent := base
	errEvent.Phase = PhaseError
	errEvent.ErrorCategory = ErrorCategoryResourceExhausted
	if err := errEvent.Validate(); err != nil {
		t.Fatalf("event error berkategori harus valid: %v", err)
	}
	bad := map[string]Event{
		"stage asing":          {Time: now, Stage: Stage("chat"), Phase: PhaseStart},
		"phase asing":          {Time: now, Stage: StageDecode, Phase: Phase("done")},
		"waktu kosong":         {Stage: StageDecode, Phase: PhaseStart},
		"error tanpa kategori": {Time: now, Stage: StageDecode, Phase: PhaseError},
		"error none":           {Time: now, Stage: StageDecode, Phase: PhaseError, ErrorCategory: ErrorCategoryNone},
		"finish berkategori":   {Time: now, Stage: StageDecode, Phase: PhaseFinish, ErrorCategory: ErrorCategoryInternal},
		"korelasi rusak":       {Time: now, Stage: StageDecode, Phase: PhaseStart, Correlation: Correlation{TenantID: "a\nb"}},
		"trace parsial":        {Time: now, Stage: StageDecode, Phase: PhaseStart, Trace: TraceContext{TraceID: "x"}},
	}
	for name, e := range bad {
		if err := e.Validate(); err == nil {
			t.Fatalf("%s: event harus ditolak", name)
		}
	}
}

// TestEventFollowingAcrossStages membuktikan acceptance T21.0: satu
// operasi dapat diikuti lintas stage dan worker hanya dengan identifier,
// tanpa field yang mampu membawa konten payload.
func TestEventFollowingAcrossStages(t *testing.T) {
	root, err := NewTraceContext(false)
	if err != nil {
		t.Fatalf("NewTraceContext: %v", err)
	}
	corr := Correlation{
		CorrelationID: "0123456789abcdef0123456789abcdef",
		RequestID:     "req-9",
		SessionID:     "sess-9",
		TenantID:      "tenant-a",
		ModelID:       "model-1",
		ModelRevision: "rev-1",
		WorkerID:      "worker-2",
	}
	now := time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)
	stages := []Stage{StageGatewayRoute, StageWorkerRPC, StageModelLoad, StageTokenize, StagePrefill, StageDecode}
	span := root
	for i, stage := range stages {
		ev := Event{Time: now.Add(time.Duration(i) * time.Millisecond), Stage: stage, Phase: PhaseFinish, Correlation: corr, Trace: span}
		if err := ev.Validate(); err != nil {
			t.Fatalf("stage %s: %v", stage, err)
		}
		data, err := json.Marshal(ev)
		if err != nil {
			t.Fatalf("marshal stage %s: %v", stage, err)
		}
		for _, forbidden := range []string{`"prompt"`, `"completion"`, `"document"`, `"content"`, `"payload"`, `"text"`} {
			if strings.Contains(string(data), forbidden) {
				t.Fatalf("event stage %s membawa field terlarang %s: %s", stage, forbidden, data)
			}
		}
		span, err = span.Child()
		if err != nil {
			t.Fatalf("child stage %s: %v", stage, err)
		}
		if span.TraceID != root.TraceID {
			t.Fatalf("trace ID berubah di stage %s", stage)
		}
	}
}
