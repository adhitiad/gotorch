package workflow

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas buffer channel stream. Buffer <= 0 memakai DefaultStreamBuffer;
// nilai besar di-clamp ke MaxStreamBuffer agar goroutine engine yang
// meneruskan event tidak pernah menumpuk antrian tak terbatas.
const (
	DefaultStreamBuffer = 64
	MaxStreamBuffer     = 1024
)

// StreamResult adalah hasil akhir satu stream run: ringkasan Run (terisi
// juga pada kegagalan) dan error penyebab bila run tidak selesai.
type StreamResult struct {
	Run *Run
	Err error
}

// RunStream adalah handle satu eksekusi yang berjalan di background.
// Events menerima setiap TraceEvent secara berurutan (channel ter-buffer
// terbatas), lalu ditutup setelah Done terisi. Pemanggil wajib membaca
// Events sampai tertutup atau memanggil Cancel; Cancel membatalkan context
// run sehingga handler yang menghormati ctx berhenti dan stream ditutup
// tanpa deadlock.
type RunStream struct {
	Events <-chan TraceEvent
	Done   <-chan StreamResult

	cancel context.CancelFunc
	once   sync.Once
}

// Cancel membatalkan eksekusi stream. Aman dipanggil berkali-kali dan pada
// stream nil.
func (s *RunStream) Cancel() {
	if s == nil {
		return
	}
	s.once.Do(func() {
		if s.cancel != nil {
			s.cancel()
		}
	})
}

// Stream menjalankan workflow di goroutine background dan meneruskan
// trace event ke channel ter-buffer terbatas (lihat DefaultStreamBuffer).
// Event yang diteruskan identik dengan Run.Trace dan OnEvent pemanggil
// (bila diisi) tetap dipanggil. Handler wajib menghormati ctx; Cancel
// pada RunStream membatalkan context run.
func (e *Engine) Stream(ctx context.Context, def *Definition, input any, opts RunOptions, buffer int) (*RunStream, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if buffer <= 0 {
		buffer = DefaultStreamBuffer
	}
	if buffer > MaxStreamBuffer {
		buffer = MaxStreamBuffer
	}
	runCtx, cancel := context.WithCancel(ctx)
	events := make(chan TraceEvent, buffer)
	done := make(chan StreamResult, 1)
	stream := &RunStream{Events: events, Done: done, cancel: cancel}

	userOnEvent := opts.OnEvent
	opts.OnEvent = func(ev TraceEvent) {
		if userOnEvent != nil {
			userOnEvent(ev)
		}
		select {
		case events <- ev:
		case <-runCtx.Done():
		}
	}

	go func() {
		defer close(events)
		defer close(done)
		defer cancel()
		run, err := e.Run(runCtx, def, input, opts)
		done <- StreamResult{Run: run, Err: err}
	}()
	return stream, nil
}

// DefinitionInspection adalah ringkasan struktural satu definisi workflow
// untuk observability/inspeksi sebelum run. Hanya identitas, urutan, dan
// jumlah node — tidak pernah isi handler atau payload.
type DefinitionInspection struct {
	Name    string
	Version string
	// Order adalah urutan topologis deterministik (sama dengan yang
	// dipakai engine).
	Order []string
	// Sinks adalah node tanpa dependensi keluar (tidak ada node lain
	// yang bergantung padanya), dalam urutan topologis.
	Sinks []string
	Kinds map[NodeKind]int
	Nodes int
}

// Inspect memvalidasi definisi lalu mengembalikan ringkasannya. Definisi
// tidak valid menghasilkan error yang sama dengan Validate.
func (d *Definition) Inspect() (DefinitionInspection, error) {
	if err := d.Validate(); err != nil {
		return DefinitionInspection{}, err
	}
	order, err := TopologicalOrder(d)
	if err != nil {
		return DefinitionInspection{}, err
	}
	dependedOn := make(map[string]bool)
	kinds := map[NodeKind]int{}
	for i := range d.Nodes {
		kinds[d.Nodes[i].Kind]++
		for _, dep := range d.Nodes[i].DependsOn {
			dependedOn[dep] = true
		}
	}
	sinks := make([]string, 0)
	for _, id := range order {
		if !dependedOn[id] {
			sinks = append(sinks, id)
		}
	}
	return DefinitionInspection{
		Name: d.Name, Version: d.Version,
		Order: order, Sinks: sinks, Kinds: kinds, Nodes: len(d.Nodes),
	}, nil
}

// RunInspection adalah ringkasan aman-untuk-log satu run: counter dan
// agregat event saja. Result (yang dapat berisi prompt, dokumen, output
// tool) sengaja tidak dimasukkan, sehingga inspection dapat dicatat ke
// log default tanpa membocorkan payload.
type RunInspection struct {
	RunID             string
	DefinitionName    string
	DefinitionVersion string
	Status            RunStatus
	StepsExecuted     int64
	ModelCalls        int64
	TokensUsed        int64
	OutputBytes       int64
	TotalEvents       int
	EventsByCategory  map[string]int
	EventsByPhase     map[TracePhase]int
	EventsByKind      map[NodeKind]int
	// TerminalReason adalah Reason event terminal terakhir (status akhir
	// run), atau kosong bila run belum mencapai keadaan terminal.
	TerminalReason string
	Paused         bool
}

// Inspect mengagregat trace run menjadi RunInspection. Run nil menghasilkan
// inspection nol dengan map kosong (bukan nil).
func (r *Run) Inspect() RunInspection {
	out := RunInspection{
		EventsByCategory: map[string]int{},
		EventsByPhase:    map[TracePhase]int{},
		EventsByKind:     map[NodeKind]int{},
	}
	if r == nil {
		return out
	}
	out.RunID = r.ID
	out.DefinitionName = r.DefinitionName
	out.DefinitionVersion = r.DefinitionVersion
	out.Status = r.Status
	out.StepsExecuted = r.StepsExecuted
	out.ModelCalls = r.ModelCalls
	out.TokensUsed = r.TokensUsed
	out.OutputBytes = r.OutputBytes
	out.TotalEvents = len(r.Trace)
	out.Paused = r.Status == RunPaused
	for _, ev := range r.Trace {
		out.EventsByCategory[ev.Category]++
		out.EventsByPhase[ev.Phase]++
		if ev.Kind != "" {
			out.EventsByKind[ev.Kind]++
		}
		if ev.Category == EventCategoryTerminal {
			out.TerminalReason = ev.Reason
		}
	}
	return out
}

// SafeLogLine memformat satu event sebagai satu baris log terstruktur.
// Hanya field struktural (seq/id/kind/phase/category/reason/step) yang
// ditulis, dengan %q untuk string agar newline dari ID tidak dapat
// menyuntikkan baris log palsu. TraceEvent tidak memiliki field payload,
// sehingga baris ini tidak pernah berisi prompt/dokumen/argumen tool/token.
func (e TraceEvent) SafeLogLine() string {
	return fmt.Sprintf("seq=%d run=%q node=%q kind=%q phase=%q category=%q reason=%q step=%d iteration=%d",
		e.Seq, e.RunID, e.NodeID, string(e.Kind), string(e.Phase), e.Category, e.Reason, e.Step, e.Iteration)
}
