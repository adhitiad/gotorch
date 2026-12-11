package distributed

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Reduce melakukan reduksi dan hanya mengembalikan hasil pada root.
func (e *CollectiveEngine) Reduce(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error) {
	if err := e.validateCollective(tensor); err != nil {
		return nil, err
	}
	if root >= e.worldSize {
		return nil, fmt.Errorf("%w: root %d must be less than world size %d", errs.ErrInvalidDistributedID, root, e.worldSize)
	}

	seq, err := e.nextSequence()
	if err != nil {
		return nil, err
	}

	req := &CollectiveRequest{
		Type:    CollectiveTypeReduce,
		Root:    root,
		Tensor:  tensor,
		Seq:     seq,
		Timeout: e.limits.CollectiveTimeout,
	}

	resultChan := make(chan *CollectiveResponse, 1)
	e.mu.Lock()
	e.pending[seq] = req
	e.done[seq] = resultChan
	e.mu.Unlock()

	go e.simulateReduce(req)

	select {
	case result := <-resultChan:
		e.mu.Lock()
		delete(e.pending, seq)
		delete(e.done, seq)
		e.mu.Unlock()
		if result.Err != nil {
			return nil, result.Err
		}
		return result.Tensor, nil
	case <-ctx.Done():
		e.mu.Lock()
		delete(e.pending, seq)
		delete(e.done, seq)
		e.mu.Unlock()
		return nil, ctx.Err()
	case <-time.After(req.Timeout):
		e.mu.Lock()
		delete(e.pending, seq)
		delete(e.done, seq)
		e.mu.Unlock()
		return nil, fmt.Errorf("%w: reduce timeout after %v", errs.ErrInvalidDistributedID, req.Timeout)
	}
}

// Barrier menunggu semua rank mencapai titik sinkronisasi yang sama.
func (e *CollectiveEngine) Barrier(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	seq, err := e.nextSequence()
	if err != nil {
		return err
	}

	req := &CollectiveRequest{
		Type:    CollectiveTypeBarrier,
		Seq:     seq,
		Timeout: e.limits.CollectiveTimeout,
	}

	resultChan := make(chan *CollectiveResponse, 1)
	e.mu.Lock()
	e.pending[seq] = req
	e.done[seq] = resultChan
	e.mu.Unlock()

	go e.simulateBarrier(req)

	select {
	case result := <-resultChan:
		e.mu.Lock()
		delete(e.pending, seq)
		delete(e.done, seq)
		e.mu.Unlock()
		return result.Err
	case <-ctx.Done():
		e.mu.Lock()
		delete(e.pending, seq)
		delete(e.done, seq)
		e.mu.Unlock()
		return ctx.Err()
	case <-time.After(req.Timeout):
		e.mu.Lock()
		delete(e.pending, seq)
		delete(e.done, seq)
		e.mu.Unlock()
		return fmt.Errorf("%w: barrier timeout after %v", errs.ErrInvalidDistributedID, req.Timeout)
	}
}

// simulateBroadcast mensimulasikan operasi broadcast untuk testing.
func (e *CollectiveEngine) simulateBroadcast(req *CollectiveRequest) {
	// Dalam implementasi nyata, ini akan mengirim tensor ke semua worker lain
	// melalui transport layer. Untuk sekarang, kita hanya mengembalikan tensor
	// yang sama (karena ini simulasi single-process).
	time.Sleep(10 * time.Millisecond)
	e.mu.Lock()
	resultChan, ok := e.done[req.Seq]
	e.mu.Unlock()
	if ok {
		select {
		case resultChan <- &CollectiveResponse{Seq: req.Seq, Tensor: req.Tensor}:
		default:
		}
	}
}

// simulateAllReduce mensimulasikan operasi all reduce untuk testing.
func (e *CollectiveEngine) simulateAllReduce(req *CollectiveRequest) {
	time.Sleep(10 * time.Millisecond)
	e.mu.Lock()
	resultChan, ok := e.done[req.Seq]
	e.mu.Unlock()
	if ok {
		select {
		case resultChan <- &CollectiveResponse{Seq: req.Seq, Tensor: req.Tensor}:
		default:
		}
	}
}

// simulateAllGather mensimulasikan operasi all gather untuk testing.
func (e *CollectiveEngine) simulateAllGather(req *CollectiveRequest) {
	time.Sleep(10 * time.Millisecond)
	e.mu.Lock()
	resultChan, ok := e.done[req.Seq]
	e.mu.Unlock()
	if ok {
		select {
		case resultChan <- &CollectiveResponse{Seq: req.Seq, Tensor: req.Tensor}:
		default:
		}
	}
}

// simulateReduce mensimulasikan operasi reduce untuk testing.
func (e *CollectiveEngine) simulateReduce(req *CollectiveRequest) {
	time.Sleep(10 * time.Millisecond)
	e.mu.Lock()
	resultChan, ok := e.done[req.Seq]
	e.mu.Unlock()
	if !ok {
		return
	}
	if req.Root == e.rank {
		select {
		case resultChan <- &CollectiveResponse{Seq: req.Seq, Tensor: req.Tensor}:
		default:
		}
		return
	}
	select {
	case resultChan <- &CollectiveResponse{Seq: req.Seq}:
	default:
	}
}

// simulateBarrier mensimulasikan operasi barrier untuk testing.
func (e *CollectiveEngine) simulateBarrier(req *CollectiveRequest) {
	time.Sleep(10 * time.Millisecond)
	e.mu.Lock()
	resultChan, ok := e.done[req.Seq]
	e.mu.Unlock()
	if ok {
		select {
		case resultChan <- &CollectiveResponse{Seq: req.Seq}:
		default:
		}
	}
}

// simulateReduceScatter mensimulasikan operasi reduce scatter untuk testing.
func (e *CollectiveEngine) simulateReduceScatter(req *CollectiveRequest) {
	time.Sleep(10 * time.Millisecond)
	e.mu.Lock()
	resultChan, ok := e.done[req.Seq]
	e.mu.Unlock()
	if ok {
		select {
		case resultChan <- &CollectiveResponse{Seq: req.Seq, Tensor: req.Tensor}:
		default:
		}
	}
}
