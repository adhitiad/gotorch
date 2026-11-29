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

// DDPTrainer adalah trainer data-parallel yang menggunakan collectives untuk
// sinkronisasi gradien antar worker.
type DDPTrainer struct {
	mu        sync.Mutex
	engine    *CollectiveEngine
	rank      uint32
	worldSize uint32
	limits    ResourceLimits
}

// NewDDPTrainer membuat trainer data-parallel baru.
func NewDDPTrainer(engine *CollectiveEngine, rank uint32, worldSize uint32, limits ResourceLimits) *DDPTrainer {
	return &DDPTrainer{
		engine:    engine,
		rank:      rank,
		worldSize: worldSize,
		limits:    limits,
	}
}

// AllReduceGradients melakukan all-reduksi gradien antar semua worker dan
// membagi hasilnya dengan world size. Gradien harus sudah dihitung secara
// lokal sebelum dipanggil.
func (d *DDPTrainer) AllReduceGradients(ctx context.Context, grads []float32) ([]float32, error) {
	if d.engine == nil {
		return nil, fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	if int64(len(grads)) > d.limits.MaxTensorElements {
		return nil, &ResourceLimitError{
			Limit:   "tensor_elements",
			Actual:  int64(len(grads)),
			Allowed: d.limits.MaxTensorElements,
		}
	}

	// Konversi gradien ke tensor byte untuk transport.
	tensorData := make([]byte, len(grads)*4)
	for i, g := range grads {
		bits := float32ToBits(g)
		tensorData[i*4] = byte(bits)
		tensorData[i*4+1] = byte(bits >> 8)
		tensorData[i*4+2] = byte(bits >> 16)
		tensorData[i*4+3] = byte(bits >> 24)
	}

	tensor := &Tensor{
		Data:  tensorData,
		DType: "float32",
		Shape: []int64{int64(len(grads))},
	}

	result, err := d.engine.AllReduce(ctx, tensor)
	if err != nil {
		return nil, fmt.Errorf("all reduce gradients: %w", err)
	}

	// Konversi hasil kembali ke float32.
	resultGrads := make([]float32, len(result.Data)/4)
	for i := 0; i < len(result.Data)/4; i++ {
		bits := uint32(result.Data[i*4]) |
			uint32(result.Data[i*4+1])<<8 |
			uint32(result.Data[i*4+2])<<16 |
			uint32(result.Data[i*4+3])<<24
		resultGrads[i] = bitsToFloat32(bits)
	}

	// Bagi dengan world size untuk mendapatkan rata-rata.
	worldSize := float32(d.worldSize)
	for i := range resultGrads {
		resultGrads[i] /= worldSize
	}

	return resultGrads, nil
}

// BroadcastModel membroadcast parameter model dari root ke semua worker.
func (d *DDPTrainer) BroadcastModel(ctx context.Context, params []float32, root uint32) ([]float32, error) {
	if d.engine == nil {
		return nil, fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	if int64(len(params)) > d.limits.MaxTensorElements {
		return nil, &ResourceLimitError{
			Limit:   "tensor_elements",
			Actual:  int64(len(params)),
			Allowed: d.limits.MaxTensorElements,
		}
	}

	tensorData := make([]byte, len(params)*4)
	for i, p := range params {
		bits := float32ToBits(p)
		tensorData[i*4] = byte(bits)
		tensorData[i*4+1] = byte(bits >> 8)
		tensorData[i*4+2] = byte(bits >> 16)
		tensorData[i*4+3] = byte(bits >> 24)
	}

	tensor := &Tensor{
		Data:  tensorData,
		DType: "float32",
		Shape: []int64{int64(len(params))},
	}

	result, err := d.engine.Broadcast(ctx, tensor, root)
	if err != nil {
		return nil, fmt.Errorf("broadcast model: %w", err)
	}

	resultParams := make([]float32, len(result.Data)/4)
	for i := 0; i < len(result.Data)/4; i++ {
		bits := uint32(result.Data[i*4]) |
			uint32(result.Data[i*4+1])<<8 |
			uint32(result.Data[i*4+2])<<16 |
			uint32(result.Data[i*4+3])<<24
		resultParams[i] = bitsToFloat32(bits)
	}

	return resultParams, nil
}

// AllGatherGradients mengumpulkan gradien dari semua worker dan mengirimkan
// gabungan ke semua worker.
func (d *DDPTrainer) AllGatherGradients(ctx context.Context, grads []float32) ([]float32, error) {
	if d.engine == nil {
		return nil, fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	if int64(len(grads)) > d.limits.MaxTensorElements {
		return nil, &ResourceLimitError{
			Limit:   "tensor_elements",
			Actual:  int64(len(grads)),
			Allowed: d.limits.MaxTensorElements,
		}
	}

	tensorData := make([]byte, len(grads)*4)
	for i, g := range grads {
		bits := float32ToBits(g)
		tensorData[i*4] = byte(bits)
		tensorData[i*4+1] = byte(bits >> 8)
		tensorData[i*4+2] = byte(bits >> 16)
		tensorData[i*4+3] = byte(bits >> 24)
	}

	tensor := &Tensor{
		Data:  tensorData,
		DType: "float32",
		Shape: []int64{int64(len(grads))},
	}

	result, err := d.engine.AllGather(ctx, tensor)
	if err != nil {
		return nil, fmt.Errorf("all gather gradients: %w", err)
	}

	// Setiap worker mengirim gradiennya, jadi total adalah len(grads) * worldSize.
	totalGrads := make([]float32, len(result.Data)/4)
	for i := 0; i < len(result.Data)/4; i++ {
		bits := uint32(result.Data[i*4]) |
			uint32(result.Data[i*4+1])<<8 |
			uint32(result.Data[i*4+2])<<16 |
			uint32(result.Data[i*4+3])<<24
		totalGrads[i] = bitsToFloat32(bits)
	}

	return totalGrads, nil
}

// ReduceScatterGradients melakukan reduksi-scatter gradien di mana setiap
// worker menerima sebagian dari hasil reduksi.
func (d *DDPTrainer) ReduceScatterGradients(ctx context.Context, grads []float32) ([]float32, error) {
	if d.engine == nil {
		return nil, fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	if int64(len(grads)) > d.limits.MaxTensorElements {
		return nil, &ResourceLimitError{
			Limit:   "tensor_elements",
			Actual:  int64(len(grads)),
			Allowed: d.limits.MaxTensorElements,
		}
	}

	tensorData := make([]byte, len(grads)*4)
	for i, g := range grads {
		bits := float32ToBits(g)
		tensorData[i*4] = byte(bits)
		tensorData[i*4+1] = byte(bits >> 8)
		tensorData[i*4+2] = byte(bits >> 16)
		tensorData[i*4+3] = byte(bits >> 24)
	}

	tensor := &Tensor{
		Data:  tensorData,
		DType: "float32",
		Shape: []int64{int64(len(grads))},
	}

	result, err := d.engine.ReduceScatter(ctx, tensor)
	if err != nil {
		return nil, fmt.Errorf("reduce scatter gradients: %w", err)
	}

	resultGrads := make([]float32, len(result.Data)/4)
	for i := 0; i < len(result.Data)/4; i++ {
		bits := uint32(result.Data[i*4]) |
			uint32(result.Data[i*4+1])<<8 |
			uint32(result.Data[i*4+2])<<16 |
			uint32(result.Data[i*4+3])<<24
		resultGrads[i] = bitsToFloat32(bits)
	}

	return resultGrads, nil
}

// float32ToBits mengonversi float32 ke uint32 bit representation.
func float32ToBits(f float32) uint32 {
	return uint32(f)
}

// bitsToFloat32 mengonversi uint32 bit representation kembali ke float32.
func bitsToFloat32(b uint32) float32 {
	return float32(b)
}

// Rank mengembalikan rank worker saat ini.
func (d *DDPTrainer) Rank() uint32 {
	return d.rank
}

// WorldSize mengembalikan jumlah worker dalam world.
func (d *DDPTrainer) WorldSize() uint32 {
	return d.worldSize
}

// SyncWithTimeout melakukan sinkronisasi dengan batas waktu. Jika konteks
// dibatalkan sebelum timeout, fungsi mengembalikan nil (bukan timeout).
func (d *DDPTrainer) SyncWithTimeout(ctx context.Context, timeout time.Duration) error {
	select {
	case <-ctx.Done():
		return nil
	case <-time.After(timeout):
		return fmt.Errorf("%w: sync timeout after %v", errs.ErrInvalidDistributedID, timeout)
	}
}
