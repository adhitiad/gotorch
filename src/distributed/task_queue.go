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

// Push menambahkan tugas ke antrian. Jika antrian penuh, akan menunggu
// hingga ada ruang atau konteks dibatalkan.
func (q *TaskQueue) Push(ctx context.Context, task TaskAssignment) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	if q.closed {
		return errors.New("task queue is closed")
	}

	for len(q.tasks) >= q.cap {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
		q.cond.Wait()
		if q.closed {
			return errors.New("task queue is closed")
		}
	}

	task.TaskID = fmt.Sprintf("task-%d", q.nextID)
	q.nextID++
	q.tasks = append(q.tasks, task)
	q.cond.Signal()
	return nil
}

// Pop mengambil tugas dari antrian. Jika antrian kosong, akan menunggu
// hingga ada tugas atau konteks dibatalkan.
func (q *TaskQueue) Pop(ctx context.Context) (TaskAssignment, error) {
	q.mu.Lock()
	defer q.mu.Unlock()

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
		return id, queue.Push(ctx, task)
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
		return selected, selectedQueue.Push(ctx, task)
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
