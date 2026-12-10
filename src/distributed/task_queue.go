package distributed

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// TaskAssignment adalah tugas yang diassign ke worker dalam distributed world.
type TaskAssignment struct {
	// TaskID adalah identifikasi unik tugas.
	TaskID string
	// WorkerID adalah worker yang ditugaskan.
	WorkerID WorkerID
	// Payload adalah data tugas yang akan diproses.
	Payload []byte
	// CreatedAt adalah waktu tugas dibuat.
	CreatedAt time.Time
	// Deadline adalah batas waktu tugas harus diselesaikan.
	Deadline time.Time
	// RetryCount adalah jumlah kali tugas telah diulang.
	RetryCount int
	// MaxRetries adalah batas maksimum retry untuk tugas ini.
	MaxRetries int
}

// TaskQueue adalah antrian tugas terbatas untuk distributed task assignment.
// TaskQueue memastikan tidak ada antrian yang tak terbatas dan membatasi
// jumlah tugas yang menunggu diproses.
type TaskQueue struct {
	mu     sync.Mutex
	cond   *sync.Cond
	tasks  []TaskAssignment
	cap    int
	closed bool
	nextID int
}

// NewTaskQueue membuat TaskQueue baru dengan kapasitas yang ditentukan.
func NewTaskQueue(capacity int) *TaskQueue {
	if capacity <= 0 {
		capacity = 1
	}
	q := &TaskQueue{
		cap:    capacity,
		tasks:  make([]TaskAssignment, 0, capacity),
		nextID: 1,
	}
	q.cond = sync.NewCond(&q.mu)
	return q
}

// watchCtx memulai goroutine penjaga yang membangunkan semua waiter
// cond saat ctx selesai; stop harus dipanggil sebelum kembali. Tanpa
// penjaga ini, cond.Wait tidak pernah terbangun oleh cancellation
// (hanya oleh Signal/Broadcast dari operasi antrian lain).
func (q *TaskQueue) watchCtx(ctx context.Context) (stop func()) {
	done := ctx.Done()
	if done == nil {
		return func() {}
	}
	stopCh := make(chan struct{})
	go func() {
		select {
		case <-done:
			q.mu.Lock()
			q.cond.Broadcast()
			q.mu.Unlock()
		case <-stopCh:
		}
	}()
	return func() { close(stopCh) }
}

// Push menambahkan tugas ke antrian. Jika antrian penuh, akan menunggu
// hingga ada ruang atau konteks dibatalkan.
func (q *TaskQueue) Push(ctx context.Context, task TaskAssignment) error {
	_, err := q.pushAssigned(ctx, task)
	return err
}

// pushAssigned sama seperti Push tetapi juga mengembalikan TaskID yang
// ditetapkan antrian, untuk rollback oleh AssignAssignment bila worker
// dicabut registrasi saat Push terblokir.
func (q *TaskQueue) pushAssigned(ctx context.Context, task TaskAssignment) (string, error) {
	q.mu.Lock()
	defer q.mu.Unlock()

	if q.closed {
		return "", errors.New("task queue is closed")
	}
	stop := q.watchCtx(ctx)
	defer stop()

	for len(q.tasks) >= q.cap {
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		default:
		}
		q.cond.Wait()
		if q.closed {
			return "", errors.New("task queue is closed")
		}
	}

	task.TaskID = fmt.Sprintf("task-%d", q.nextID)
	q.nextID++
	q.tasks = append(q.tasks, task)
	q.cond.Signal()
	return task.TaskID, nil
}

// removeByID menghapus satu tugas berdasarkan TaskID; dipakai rollback
// AssignAssignment. Mengembalikan false bila tidak ditemukan.
func (q *TaskQueue) removeByID(id string) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	for i := range q.tasks {
		if q.tasks[i].TaskID == id {
			q.tasks = append(q.tasks[:i], q.tasks[i+1:]...)
			q.cond.Signal()
			return true
		}
	}
	return false
}

// Pop mengambil tugas dari antrian. Jika antrian kosong, akan menunggu
// hingga ada tugas atau konteks dibatalkan.
func (q *TaskQueue) Pop(ctx context.Context) (TaskAssignment, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	stop := q.watchCtx(ctx)
	defer stop()

	for len(q.tasks) == 0 {
		if q.closed {
			return TaskAssignment{}, errors.New("task queue is closed")
		}
		select {
		case <-ctx.Done():
			return TaskAssignment{}, ctx.Err()
		default:
		}
		q.cond.Wait()
	}

	task := q.tasks[0]
	q.tasks = q.tasks[1:]
	q.cond.Signal()
	return task, nil
}

// Len mengembalikan jumlah tugas yang menunggu dalam antrian.
func (q *TaskQueue) Len() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.tasks)
}

// Cap mengembalikan kapasitas maksimal antrian.
func (q *TaskQueue) Cap() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.cap
}

// Close menutup antrian dan membebaskan semua waiter.
func (q *TaskQueue) Close() error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed {
		return nil
	}
	q.closed = true
	q.cond.Broadcast()
	return nil
}

// IsClosed mengembalikan true jika antrian telah ditutup.
func (q *TaskQueue) IsClosed() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.closed
}

// TaskAssignmentPolicy menentukan cara tugas diassign ke worker.
type TaskAssignmentPolicy uint8

const (
	// RoundRobinAssignment mendistribusikan tugas secara berurutan ke setiap worker.
	RoundRobinTaskAssignment TaskAssignmentPolicy = iota + 1
	// LeastLoadedAssignment mengirimkan tugas ke worker dengan beban terendah.
	LeastLoadedTaskAssignment
)

// TaskAssigner mengelola pembagian tugas ke worker dalam distributed world.
type TaskAssigner struct {
	mu      sync.Mutex
	workers map[WorkerID]*TaskQueue
	order   []WorkerID
	policy  TaskAssignmentPolicy
	next    int
}

// NewTaskAssigner membuat TaskAssigner baru dengan kebijakan yang ditentukan.
func NewTaskAssigner(policy TaskAssignmentPolicy) *TaskAssigner {
	return &TaskAssigner{
		workers: make(map[WorkerID]*TaskQueue),
		policy:  policy,
	}
}

// RegisterWorker mendaftarkan worker dengan antrian tugas sendiri.
func (ta *TaskAssigner) RegisterWorker(workerID WorkerID, queueCapacity int) {
	ta.mu.Lock()
	defer ta.mu.Unlock()
	if _, exists := ta.workers[workerID]; !exists {
		ta.order = append(ta.order, workerID)
	}
	ta.workers[workerID] = NewTaskQueue(queueCapacity)
}

// UnregisterWorker menghapus worker dari assigner.
func (ta *TaskAssigner) UnregisterWorker(workerID WorkerID) {
	ta.mu.Lock()
	defer ta.mu.Unlock()
	delete(ta.workers, workerID)
	for index, id := range ta.order {
		if id == workerID {
			ta.order = append(ta.order[:index], ta.order[index+1:]...)
			break
		}
	}
}

// AssignAssignment menetapkan tugas ke worker sesuai kebijakan.
func (ta *TaskAssigner) AssignAssignment(ctx context.Context, task TaskAssignment) (WorkerID, error) {
	ta.mu.Lock()
	if len(ta.workers) == 0 {
		ta.mu.Unlock()
		return "", errors.New("no workers available")
	}

	// pushAndVerify mendorong lalu memverifikasi ulang registrasi di
	// bawah ta.mu: bila worker dicabut/dijadwal ulang oleh
	// RescheduleFailedWorker selagi Push terblokir, tugas yang baru
	// masuk ke antrian yatim itu di-rollback dan error dilaporkan agar
	// pemanggil dapat mencoba lagi — bukan sukses palsu.
	pushAndVerify := func(id WorkerID, queue *TaskQueue) (WorkerID, error) {
		assignedID, err := queue.pushAssigned(ctx, task)
		if err != nil {
			return id, err
		}
		ta.mu.Lock()
		current, still := ta.workers[id]
		ta.mu.Unlock()
		if !still || current != queue {
			queue.removeByID(assignedID)
			return id, fmt.Errorf("%w: worker %q unregistered during assignment", errs.ErrInvalidState, id)
		}
		return id, nil
	}

	switch ta.policy {
	case RoundRobinTaskAssignment:
		if len(ta.order) == 0 {
			ta.mu.Unlock()
			return "", errors.New("no workers available")
		}
		id := ta.order[ta.next%len(ta.order)]
		ta.next++
		queue := ta.workers[id]
		ta.mu.Unlock()
		return pushAndVerify(id, queue)
	case LeastLoadedTaskAssignment:
		var selected WorkerID
		var selectedQueue *TaskQueue
		var minLen int = -1
		for id, q := range ta.workers {
			l := q.Len()
			if minLen == -1 || l < minLen {
				minLen = l
				selected = id
				selectedQueue = q
			}
		}
		ta.mu.Unlock()
		return pushAndVerify(selected, selectedQueue)
	default:
		ta.mu.Unlock()
		return "", fmt.Errorf("%w: unknown task assignment policy %d", errs.ErrInvalidArgument, ta.policy)
	}
}

// Close menutup semua antrian worker.
func (ta *TaskAssigner) Close() error {
	ta.mu.Lock()
	defer ta.mu.Unlock()
	for _, q := range ta.workers {
		if err := q.Close(); err != nil {
			return err
		}
	}
	ta.workers = make(map[WorkerID]*TaskQueue)
	ta.order = nil
	return nil
}

// RescheduleResult mencatat tugas yang dipindahkan dan yang tidak dapat
// diulang karena batas retry sudah habis.
type RescheduleResult struct {
	Reassigned   []TaskAssignment
	DeadLettered []TaskAssignment
}

// WorkerIDs mengembalikan worker yang terdaftar dalam urutan registrasi.
func (ta *TaskAssigner) WorkerIDs() []WorkerID {
	ta.mu.Lock()
	defer ta.mu.Unlock()
	return append([]WorkerID(nil), ta.order...)
}

// PendingTasks mengembalikan salinan tugas yang masih menunggu pada worker.
func (ta *TaskAssigner) PendingTasks(workerID WorkerID) []TaskAssignment {
	ta.mu.Lock()
	defer ta.mu.Unlock()
	queue, ok := ta.workers[workerID]
	if !ok {
		return nil
	}
	queue.mu.Lock()
	defer queue.mu.Unlock()
	return append([]TaskAssignment(nil), queue.tasks...)
}

// RescheduleFailedWorker memindahkan seluruh tugas pending dari worker yang
// gagal ke worker sehat. Tugas dengan MaxRetries > 0 dan RetryCount yang sudah
// mencapai batas dikembalikan sebagai DeadLettered, bukan dijalankan ulang.
//
// Fungsi ini tidak mengubah antrian bila tidak ada worker sehat atau kapasitas
// antrian sehat tidak cukup; pemanggil dapat mencoba lagi setelah consumer
// mengosongkan antrian. Pemanggilan berulang untuk worker yang sama aman dan
// tidak menggandakan tugas.
func (ta *TaskAssigner) RescheduleFailedWorker(ctx context.Context, workerID WorkerID) (RescheduleResult, error) {
	if ctx == nil {
		return RescheduleResult{}, fmt.Errorf("%w: context must not be nil", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return RescheduleResult{}, err
	}

	ta.mu.Lock()
	defer ta.mu.Unlock()

	failedQueue, ok := ta.workers[workerID]
	if !ok {
		return RescheduleResult{}, nil
	}
	if ta.policy != RoundRobinTaskAssignment && ta.policy != LeastLoadedTaskAssignment {
		return RescheduleResult{}, fmt.Errorf("%w: unknown task assignment policy %d", errs.ErrInvalidArgument, ta.policy)
	}

	healthy := make([]WorkerID, 0, len(ta.order))
	for _, id := range ta.order {
		if id != workerID {
			if _, exists := ta.workers[id]; exists {
				healthy = append(healthy, id)
			}
		}
	}
	if len(healthy) == 0 {
		return RescheduleResult{}, fmt.Errorf("%w: no healthy workers available to reschedule %q", errs.ErrInvalidState, workerID)
	}

	tasks := failedQueue.drain()
	result := RescheduleResult{}
	retryable := make([]TaskAssignment, 0, len(tasks))
	for _, task := range tasks {
		if task.MaxRetries > 0 && task.RetryCount >= task.MaxRetries {
			result.DeadLettered = append(result.DeadLettered, task)
			continue
		}
		task.RetryCount++
		retryable = append(retryable, task)
	}

	totalFree := 0
	for _, id := range healthy {
		totalFree += ta.workers[id].freeCapacity()
	}
	if totalFree < len(retryable) {
		failedQueue.restore(tasks)
		return RescheduleResult{}, &ResourceLimitError{
			Limit:   "task_queue_capacity",
			Actual:  int64(len(retryable)),
			Allowed: int64(totalFree),
		}
	}

	delete(ta.workers, workerID)
	for index, id := range ta.order {
		if id == workerID {
			ta.order = append(ta.order[:index], ta.order[index+1:]...)
			break
		}
	}

	for _, task := range retryable {
		target, err := ta.pickRescheduleWorkerLocked(healthy)
		if err != nil {
			return result, err
		}
		if !ta.workers[target].pushExisting(task) {
			return result, fmt.Errorf("%w: healthy queue %q rejected a rescheduled task", errs.ErrInvalidState, target)
		}
		result.Reassigned = append(result.Reassigned, task)
	}
	return result, nil
}

func (ta *TaskAssigner) pickRescheduleWorkerLocked(healthy []WorkerID) (WorkerID, error) {
	switch ta.policy {
	case RoundRobinTaskAssignment:
		target := healthy[ta.next%len(healthy)]
		ta.next++
		return target, nil
	case LeastLoadedTaskAssignment:
		target := healthy[0]
		best := ta.workers[target].Len()
		for _, id := range healthy[1:] {
			if load := ta.workers[id].Len(); load < best {
				target = id
				best = load
			}
		}
		return target, nil
	default:
		return "", fmt.Errorf("%w: unknown task assignment policy %d", errs.ErrInvalidArgument, ta.policy)
	}
}

// drain mengambil seluruh tugas pending tanpa menunggu.
func (q *TaskQueue) drain() []TaskAssignment {
	q.mu.Lock()
	defer q.mu.Unlock()
	tasks := append([]TaskAssignment(nil), q.tasks...)
	q.tasks = nil
	q.cond.Broadcast()
	return tasks
}

// restore mengembalikan tugas yang sebelumnya di-drain. Kapasitas tidak
// diperiksa karena jumlahnya tidak melebihi isi awal antrian.
func (q *TaskQueue) restore(tasks []TaskAssignment) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.tasks = append(q.tasks, tasks...)
	q.cond.Broadcast()
}

// freeCapacity mengembalikan jumlah slot kosong saat ini.
func (q *TaskQueue) freeCapacity() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed {
		return 0
	}
	return q.cap - len(q.tasks)
}

// pushExisting menambahkan tugas yang sudah memiliki TaskID tanpa menunggu.
func (q *TaskQueue) pushExisting(task TaskAssignment) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed || len(q.tasks) >= q.cap {
		return false
	}
	q.tasks = append(q.tasks, task)
	q.cond.Signal()
	return true
}
