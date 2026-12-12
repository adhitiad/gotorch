package distributed

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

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

	for i, task := range retryable {
		target, err := ta.pickRescheduleWorkerLocked(healthy)
		if err != nil {
			failedQueue.restore(retryable[i:])
			return result, err
		}
		if !ta.workers[target].pushExisting(task) {
			failedQueue.restore(retryable[i:])
			return result, fmt.Errorf("%w: healthy queue %q rejected a rescheduled task", errs.ErrInvalidState, target)
		}
		result.Reassigned = append(result.Reassigned, task)
	}

	delete(ta.workers, workerID)
	for index, id := range ta.order {
		if id == workerID {
			ta.order = append(ta.order[:index], ta.order[index+1:]...)
			break
		}
	}
	// Queue gagal sudah terkuras; tutup agar waiter Pop yang
	// terblokir padanya bangun dengan error, bukan menggantung
	// pada queue yatim (kelas D2-2).
	_ = failedQueue.Close()
	return result, nil
}

func (ta *TaskAssigner) pickRescheduleWorkerLocked(healthy []WorkerID) (WorkerID, error) {
	switch ta.policy {
	case RoundRobinTaskAssignment:
		// Lewati antrian penuh: totalFree menjamin ada slot di suatu
		// tempat, tetapi target round-robin berikutnya dapat saja penuh.
		for offset := 0; offset < len(healthy); offset++ {
			idx := (ta.next + offset) % len(healthy)
			if ta.workers[healthy[idx]].freeCapacity() > 0 {
				ta.next = idx + 1
				return healthy[idx], nil
			}
		}
		return "", fmt.Errorf("%w: no healthy queue with capacity", errs.ErrInvalidState)
	case LeastLoadedTaskAssignment:
		// Hanya queue dengan slot bebas yang boleh dipilih:
		// membandingkan panjang saja memilih queue penuh
		// terpendek dan pushExisting gagal walau kapasitas total
		// mencukupi (regresi D2-5).
		var target WorkerID
		found := false
		best := 0
		for _, id := range healthy {
			if ta.workers[id].freeCapacity() <= 0 {
				continue
			}
			if load := ta.workers[id].Len(); !found || load < best {
				target = id
				best = load
				found = true
			}
		}
		if !found {
			return "", fmt.Errorf("%w: no healthy queue with capacity", errs.ErrInvalidState)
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
