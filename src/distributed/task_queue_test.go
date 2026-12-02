package distributed

import (
	"context"
	"testing"
	"time"
)

func TestTaskQueuePushPop(t *testing.T) {
	q := NewTaskQueue(3)

	task1 := TaskAssignment{TaskID: "task-1", WorkerID: "w1"}
	task2 := TaskAssignment{TaskID: "task-2", WorkerID: "w2"}

	if err := q.Push(context.Background(), task1); err != nil {
		t.Fatalf("Push task1: %v", err)
	}
	if err := q.Push(context.Background(), task2); err != nil {
		t.Fatalf("Push task2: %v", err)
	}

	if q.Len() != 2 {
		t.Fatalf("Len = %d, want 2", q.Len())
	}

	t1, err := q.Pop(context.Background())
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	if t1.TaskID != "task-1" {
		t.Fatalf("Pop task ID = %s, want task-1", t1.TaskID)
	}

	t2, err := q.Pop(context.Background())
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	if t2.TaskID != "task-2" {
		t.Fatalf("Pop task ID = %s, want task-2", t2.TaskID)
	}

	if q.Len() != 0 {
		t.Fatalf("Len after pop = %d, want 0", q.Len())
	}
}

func TestTaskQueueClose(t *testing.T) {
	q := NewTaskQueue(3)

	if err := q.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !q.IsClosed() {
		t.Fatal("IsClosed should be true after Close")
	}

	if err := q.Push(context.Background(), TaskAssignment{}); err == nil {
		t.Fatal("Push on closed queue should fail")
	}
	if _, err := q.Pop(context.Background()); err == nil {
		t.Fatal("Pop on closed queue should fail")
	}
}

func TestTaskAssigner(t *testing.T) {
	ta := NewTaskAssigner(RoundRobinTaskAssignment)

	ta.RegisterWorker("w1", 50)
	ta.RegisterWorker("w2", 50)

	task := TaskAssignment{Payload: []byte("test")}

	for round := 0; round < 20; round++ {
		w1, err := ta.AssignAssignment(context.Background(), task)
		if err != nil {
			t.Fatalf("AssignAssignment: %v", err)
		}

		w2, err := ta.AssignAssignment(context.Background(), task)
		if err != nil {
			t.Fatalf("AssignAssignment: %v", err)
		}

		if w1 == w2 {
			t.Fatal("AssignAssignment should assign to different workers for round-robin")
		}
	}

	if err := ta.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestTaskAssignerRoundRobinAfterUnregister(t *testing.T) {
	ta := NewTaskAssigner(RoundRobinTaskAssignment)
	ta.RegisterWorker("w1", 10)
	ta.RegisterWorker("w2", 10)

	if _, err := ta.AssignAssignment(context.Background(), TaskAssignment{}); err != nil {
		t.Fatalf("AssignAssignment: %v", err)
	}
	ta.UnregisterWorker("w1")
	for round := 0; round < 5; round++ {
		worker, err := ta.AssignAssignment(context.Background(), TaskAssignment{})
		if err != nil {
			t.Fatalf("AssignAssignment setelah unregister: %v", err)
		}
		if worker != "w2" {
			t.Fatalf("worker = %q, want w2", worker)
		}
	}
	if err := ta.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestTaskAssignerEmpty(t *testing.T) {
	ta := NewTaskAssigner(RoundRobinTaskAssignment)

	if _, err := ta.AssignAssignment(context.Background(), TaskAssignment{}); err == nil {
		t.Fatal("AssignAssignment with no workers should fail")
	}
}

func TestTaskQueueBounded(t *testing.T) {
	q := NewTaskQueue(2)

	if err := q.Push(context.Background(), TaskAssignment{}); err != nil {
		t.Fatalf("Push 1: %v", err)
	}
	if err := q.Push(context.Background(), TaskAssignment{}); err != nil {
		t.Fatalf("Push 2: %v", err)
	}

	// Queue is full. Use a goroutine to push in background and verify it blocks.
	done := make(chan error, 1)
	go func() {
		done <- q.Push(context.Background(), TaskAssignment{})
	}()

	select {
	case err := <-done:
		t.Fatalf("Push to full queue should block: %v", err)
	case <-time.After(50 * time.Millisecond):
		// Queue is full, push is blocked as expected
	}

	// Close the queue to unblock the push
	if err := q.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Read from done to unblock Push goroutine
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("Push on closed queue should return error")
		}
	case <-time.After(100 * time.Millisecond):
		t.Fatal("Push did not return after close")
	}

	// After close, Pop should return an error once queue is drained.
	for i := 0; i < 2; i++ {
		if _, err := q.Pop(context.Background()); err != nil {
			t.Fatalf("Pop %d: %v", i, err)
		}
	}
	if _, err := q.Pop(context.Background()); err == nil {
		t.Fatal("Pop on closed empty queue should fail")
	}
}
