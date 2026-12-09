// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// CollectiveRequest adalah permintaan satu operasi kolektif.
type CollectiveRequest struct {
	// Type adalah jenis operasi kolektif.
	Type CollectiveType
	// Root adalah rank root untuk broadcast (diabaikan untuk kolektif lainnya).
	Root uint32
	// Tensor adalah data tensor yang akan dikomputasi kolektif.
	Tensor *Tensor
	// Seq adalah nomor urutan untuk ordering.
	Seq uint64
	// Timeout adalah batas waktu untuk operasi ini.
	Timeout time.Duration
}

// CollectiveResponse adalah hasil satu operasi kolektif.
type CollectiveResponse struct {
	// Seq adalah nomor urutan yang cocok dengan request.
	Seq uint64
	// Tensor adalah hasil kolektif (hanya valid pada root untuk broadcast).
	Tensor *Tensor
	// Err adalah error jika operasi gagal.
	Err error
}

// Tensor adalah representasi ringan data tensor untuk kolektif.
// Implementasi sebenarnya berada di paket tensor; paket distributed hanya
// menyimpan referensi byte untuk transportasi antar worker.
type Tensor struct {
	// Data adalah payload tensor dalam bentuk byte.
	Data []byte
	// DType adalah jenis data elemen tensor.
	DType string
	// Shape adalah dimensi tensor.
	Shape []int64
}

// CollectiveEngine mengelola operasi kolektif antara worker dalam satu world.
type CollectiveEngine struct {
	mu        sync.Mutex
	rank      uint32
	worldSize uint32
	limits    ResourceLimits
	// pending menyimpan request kolektif yang sedang diproses, diurutkan menurut Seq.
	pending map[uint64]*CollectiveRequest
	// results menyimpan hasil kolektif yang sudah selesai, diurutkan menurut Seq.
	results map[uint64]*CollectiveResponse
	// done menyimpan channel untuk menunggu hasil kolektif.
	done map[uint64]chan *CollectiveResponse
	// nextSeq adalah nomor urutan berikutnya.
	nextSeq uint64
}

// Rank mengembalikan rank engine simulasi ini.
func (e *CollectiveEngine) Rank() uint32 {
	if e == nil {
		return 0
	}
	return e.rank
}

// WorldSize mengembalikan world size engine simulasi ini.
func (e *CollectiveEngine) WorldSize() uint32 {
	if e == nil {
		return 0
	}
	return e.worldSize
}

// NewCollectiveEngine membuat engine kolektif baru.
func NewCollectiveEngine(rank uint32, worldSize uint32, limits ResourceLimits) *CollectiveEngine {
	return &CollectiveEngine{
		rank:      rank,
		worldSize: worldSize,
		limits:    limits,
		pending:   make(map[uint64]*CollectiveRequest),
		results:   make(map[uint64]*CollectiveResponse),
		done:      make(map[uint64]chan *CollectiveResponse),
		nextSeq:   1,
	}
}

func (e *CollectiveEngine) validateCollective(tensor *Tensor) error {
	if e == nil {
		return fmt.Errorf("%w: nil collective engine", errs.ErrInvalidArgument)
	}
	if err := e.limits.Validate(); err != nil {
		return err
	}
	if e.worldSize == 0 || e.rank >= e.worldSize {
		return fmt.Errorf("%w: rank %d must be less than non-zero world size %d", errs.ErrInvalidDistributedID, e.rank, e.worldSize)
	}
	if tensor == nil {
		return fmt.Errorf("%w: nil collective tensor", errs.ErrInvalidArgument)
	}
	if int64(len(tensor.Data)) > e.limits.MaxTensorBytes {
		return &ResourceLimitError{
			Limit:   "tensor_bytes",
			Actual:  int64(len(tensor.Data)),
			Allowed: e.limits.MaxTensorBytes,
		}
	}
	return nil
}

func (e *CollectiveEngine) nextSequence() (uint64, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.nextSeq == 0 {
		return 0, fmt.Errorf("%w: collective sequence exhausted", errs.ErrInvalidState)
	}
	seq := e.nextSeq
	e.nextSeq++
	return seq, nil
}

// Broadcast mengirimkan tensor dari root ke semua worker dalam world.
// Jika rank pemanggil adalah root, tensor akan dikirim ke semua worker lain.
// Jika rank pemanggil bukan root, tensor akan diterima dari root.
// Operasi ini berurutan (ordered) berdasarkan Seq.
func (e *CollectiveEngine) Broadcast(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error) {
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
		Type:    CollectiveTypeBroadcast,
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

	// Simulasi pengiriman ke semua worker (dalam implementasi nyata, ini akan
	// menggunakan transport layer yang sebenarnya).
	go e.simulateBroadcast(req)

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
		return nil, fmt.Errorf("%w: broadcast timeout after %v", errs.ErrInvalidDistributedID, req.Timeout)
	}
}

// AllReduce melakukan reduksi semua tensor dari semua worker dan mengirimkan
// hasilnya kembali ke semua worker. Operasi ini berurutan berdasarkan Seq.
func (e *CollectiveEngine) AllReduce(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	if err := e.validateCollective(tensor); err != nil {
		return nil, err
	}

	seq, err := e.nextSequence()
	if err != nil {
		return nil, err
	}

	req := &CollectiveRequest{
		Type:    CollectiveTypeAllReduce,
		Tensor:  tensor,
		Seq:     seq,
		Timeout: e.limits.CollectiveTimeout,
	}

	resultChan := make(chan *CollectiveResponse, 1)
	e.mu.Lock()
	e.pending[seq] = req
	e.done[seq] = resultChan
	e.mu.Unlock()

	go e.simulateAllReduce(req)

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
		return nil, fmt.Errorf("%w: all reduce timeout after %v", errs.ErrInvalidDistributedID, req.Timeout)
	}
}

// AllGather mengumpulkan tensor dari semua worker dan mengirimkan hasil
// gabungan ke semua worker.
func (e *CollectiveEngine) AllGather(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	if err := e.validateCollective(tensor); err != nil {
		return nil, err
	}

	seq, err := e.nextSequence()
	if err != nil {
		return nil, err
	}

	req := &CollectiveRequest{
		Type:    CollectiveTypeAllGather,
		Tensor:  tensor,
		Seq:     seq,
		Timeout: e.limits.CollectiveTimeout,
	}

	resultChan := make(chan *CollectiveResponse, 1)
	e.mu.Lock()
	e.pending[seq] = req
	e.done[seq] = resultChan
	e.mu.Unlock()

	go e.simulateAllGather(req)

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
		return nil, fmt.Errorf("%w: all gather timeout after %v", errs.ErrInvalidDistributedID, req.Timeout)
	}
}

// ReduceScatter melakukan reduksi dan membagi hasilnya ke semua worker.
func (e *CollectiveEngine) ReduceScatter(ctx context.Context, tensor *Tensor) (*Tensor, error) {
	if err := e.validateCollective(tensor); err != nil {
		return nil, err
	}

	seq, err := e.nextSequence()
	if err != nil {
		return nil, err
	}

	req := &CollectiveRequest{
		Type:    CollectiveTypeReduceScatter,
		Tensor:  tensor,
		Seq:     seq,
		Timeout: e.limits.CollectiveTimeout,
	}

	resultChan := make(chan *CollectiveResponse, 1)
	e.mu.Lock()
	e.pending[seq] = req
	e.done[seq] = resultChan
	e.mu.Unlock()

	go e.simulateReduceScatter(req)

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
		return nil, fmt.Errorf("%w: reduce scatter timeout after %v", errs.ErrInvalidDistributedID, req.Timeout)
	}
}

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
