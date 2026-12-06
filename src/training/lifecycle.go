package training

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// TrainerState adalah status siklus hidup satu trainer. Setiap driver
// (Trainer, TrainLoop, EvalLoop, OptimizerTrainer) memiliki satu status;
// State() dan Progress() mengembalikannya sebagai potret yang aman dibaca
// dari goroutine mana pun, termasuk dari dalam callback.
type TrainerState int

const (
	// StateInitialized adalah status awal sebelum run pertama dimulai.
	StateInitialized TrainerState = iota
	// StateTraining berarti run pelatihan sedang berjalan.
	StateTraining
	// StateEvaluating berarti run evaluasi sedang berjalan.
	StateEvaluating
	// StateCheckpointing berarti trainer sedang menulis checkpoint. Status
	// ini sudah terdefinisi dan teruji pada mesinnya; integrasi penulisan
	// checkpoint di tengah run menunggu T7.4.
	StateCheckpointing
	// StateCompleted berarti run terakhir selesai tanpa error.
	StateCompleted
	// StateCancelled berarti run terakhir berhenti karena konteks batal.
	StateCancelled
	// StateFailed berarti run terakhir berhenti karena error.
	StateFailed
	// StateClosed adalah status akhir permanen setelah Close.
	StateClosed
)

// String mengembalikan nama kanonik status.
func (s TrainerState) String() string {
	switch s {
	case StateInitialized:
		return "initialized"
	case StateTraining:
		return "training"
	case StateEvaluating:
		return "evaluating"
	case StateCheckpointing:
		return "checkpointing"
	case StateCompleted:
		return "completed"
	case StateCancelled:
		return "cancelled"
	case StateFailed:
		return "failed"
	case StateClosed:
		return "closed"
	default:
		return "unknown"
	}
}

// Progress adalah potret progres satu trainer pada satu titik waktu.
type Progress struct {
	// State adalah status trainer saat potret diambil.
	State TrainerState
	// Epoch adalah epok yang sedang berjalan (mulai dari 1); 0 sebelum run
	// dimulai. EvalLoop tidak memiliki epok sehingga selalu 0.
	Epoch int
	// BatchIndex adalah indeks batch terakhir yang dimulai dalam epok saat
	// ini (mulai dari 0, sama dengan indeks pada callback).
	BatchIndex int64
	// Step adalah jumlah batch yang selesai diproses pada run ini.
	Step int64
	// EpochsCompleted adalah jumlah epok yang selesai penuh pada run ini.
	EpochsCompleted int
	// EpochsTotal adalah total epok yang direncanakan pada run ini.
	// EvalLoop melaporkan 1 (satu lintasan evaluasi).
	EpochsTotal int
	// BatchesPerEpoch adalah jumlah batch per epok pada run ini.
	BatchesPerEpoch int64
	// StopRequested melaporkan apakah penghentian anggun sudah diminta
	// untuk run yang sedang berjalan (lihat RequestStop pada driver).
	StopRequested bool
}

// CanTransition melaporkan apakah mesin status mengizinkan transisi
// from -> to. Transisi ke status yang sama selalu ditolak.
func CanTransition(from, to TrainerState) bool {
	if from == to {
		return false
	}
	switch from {
	case StateInitialized:
		switch to {
		case StateTraining, StateEvaluating, StateCheckpointing, StateCancelled, StateClosed:
			return true
		}
	case StateTraining, StateEvaluating, StateCheckpointing:
		switch to {
		case StateTraining, StateEvaluating, StateCheckpointing, StateCompleted, StateCancelled, StateFailed:
			return true
		}
	case StateCompleted, StateCancelled, StateFailed:
		switch to {
		case StateTraining, StateEvaluating, StateCheckpointing, StateClosed:
			return true
		}
	}
	return false
}

// lifecycle adalah mesin status internal satu trainer. Semua metode aman
// untuk panggilan konkuren dan aman pada receiver nil (zero value driver
// yang tidak dibangun lewat konstruktor berperilaku seperti no-op).
type lifecycle struct {
	mu           sync.Mutex
	state        TrainerState
	epoch        int
	batchIndex   int64
	step         int64
	epochsDone   int
	epochsTotal  int
	batchesPerEp int64
	stop         bool
}

func newLifecycle() *lifecycle {
	return &lifecycle{state: StateInitialized}
}

func (l *lifecycle) State() TrainerState {
	if l == nil {
		return StateInitialized
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.state
}

func (l *lifecycle) Snapshot() Progress {
	if l == nil {
		return Progress{State: StateInitialized}
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return Progress{
		State:           l.state,
		Epoch:           l.epoch,
		BatchIndex:      l.batchIndex,
		Step:            l.step,
		EpochsCompleted: l.epochsDone,
		EpochsTotal:     l.epochsTotal,
		BatchesPerEpoch: l.batchesPerEp,
		StopRequested:   l.stop,
	}
}

// transitionLocked memindahkan status; pemanggil harus memegang l.mu.
func (l *lifecycle) transitionLocked(to TrainerState) error {
	if !CanTransition(l.state, to) {
		return fmt.Errorf("%w: invalid trainer state transition %s -> %s",
			errs.ErrInvalidState, l.state, to)
	}
	l.state = to
	return nil
}

func (l *lifecycle) transition(to TrainerState) error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.transitionLocked(to)
}

// begin memulai run baru dari status initialized atau status terminal
// (completed/cancelled/failed): progres direset lalu status berpindah ke
// kind. Run yang dipanggil ulang setelah status terminal berarti restart
// dari epok pertama; resume di tengah run adalah ranah checkpoint (T7.4).
// Panggilan saat run lain masih aktif, atau setelah Close, ditolak.
func (l *lifecycle) begin(kind TrainerState, totalEpochs int, batchesPerEpoch int64) error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	switch l.state {
	case StateTraining, StateEvaluating, StateCheckpointing:
		return fmt.Errorf("%w: trainer already running in state %s",
			errs.ErrInvalidState, l.state)
	case StateClosed:
		return fmt.Errorf("%w: trainer is closed", errs.ErrInvalidState)
	}
	if err := l.transitionLocked(kind); err != nil {
		return err
	}
	l.epoch = 0
	l.batchIndex = 0
	l.step = 0
	l.epochsDone = 0
	l.epochsTotal = totalEpochs
	l.batchesPerEp = batchesPerEpoch
	l.stop = false
	return nil
}

// requestStop menandai run aktif untuk berhenti secara anggun pada batas
// batch/epok berikutnya. Aman dipanggil dari goroutine mana pun, termasuk
// dari dalam callback.
func (l *lifecycle) requestStop() {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.stop = true
}

func (l *lifecycle) stopRequested() bool {
	if l == nil {
		return false
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.stop
}

// finish menutup run aktif: cancelled bila konteks batal, failed bila err
// tidak nil, selain itu completed. Transisi dari status aktif selalu valid
// menurut tabel, sehingga error transisi (yang mustahil) diabaikan.
func (l *lifecycle) finish(ctx context.Context, err error) {
	if l == nil {
		return
	}
	to := StateCompleted
	if err != nil {
		to = StateFailed
		if ctx != nil && ctx.Err() != nil {
			to = StateCancelled
		}
	}
	_ = l.transition(to)
}

func (l *lifecycle) setEpoch(epoch int) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.epoch = epoch
	l.batchIndex = 0
}

func (l *lifecycle) setBatch(batchIndex int64) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.batchIndex = batchIndex
}

func (l *lifecycle) completeBatch() {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.step++
}

func (l *lifecycle) completeEpoch(epoch int) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.epochsDone = epoch
}

// reset mengembalikan trainer ke initialized dengan progres nol. Dari
// status aktif atau closed, reset ditolak.
func (l *lifecycle) reset() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	switch l.state {
	case StateTraining, StateEvaluating, StateCheckpointing:
		return fmt.Errorf("%w: cannot reset trainer in state %s while running",
			errs.ErrInvalidState, l.state)
	case StateClosed:
		return fmt.Errorf("%w: trainer is closed", errs.ErrInvalidState)
	}
	l.state = StateInitialized
	l.epoch = 0
	l.batchIndex = 0
	l.step = 0
	l.epochsDone = 0
	l.epochsTotal = 0
	l.batchesPerEp = 0
	l.stop = false
	return nil
}

// close menutup trainer secara permanen. Dari status aktif, close ditolak
// (hentikan run lewat pembatalan konteks terlebih dahulu). Idempoten pada
// trainer yang sudah closed.
func (l *lifecycle) close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	switch l.state {
	case StateTraining, StateEvaluating, StateCheckpointing:
		return fmt.Errorf("%w: cannot close trainer in state %s while running",
			errs.ErrInvalidState, l.state)
	case StateClosed:
		return nil
	}
	l.state = StateClosed
	return nil
}

// beginCheckpointing dan endCheckpointing adalah primitif transisi menuju
// dan dari status checkpointing, dipakai integrasi checkpoint T7.4.
func (l *lifecycle) beginCheckpointing() error {
	return l.transition(StateCheckpointing)
}

func (l *lifecycle) endCheckpointing(returnTo TrainerState) error {
	return l.transition(returnTo)
}

// enforceModuleMode memasang mode train/eval pada modul selama run dan
// mengembalikan fungsi pemulih mode sebelumnya. Modul nil menghasilkan
// fungsi kosong.
func enforceModuleMode(module nn.Module, training bool) func() {
	if module == nil {
		return func() {}
	}
	previous := module.IsTraining()
	module.Train(training)
	return func() { module.Train(previous) }
}
