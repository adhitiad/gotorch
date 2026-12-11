package distributed

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// aggregateLoss mengagregasi loss dan jumlah batch antar worker.
// Mengembalikan (totalLoss, totalBatchCount, error).
// Jika engine nil atau worldSize <= 1, mengembalikan nilai lokal.
func (d *DDPTrainer) aggregateLoss(ctx context.Context, localLoss float64, localCount int64) (float64, int64, error) {
	if d.engine == nil || d.worldSize <= 1 {
		return localLoss, localCount, nil
	}

	// Encode [lossSum, batchCount] sebagai float32 untuk AllReduce.
	payload := []float32{float32(localLoss), float32(localCount)}
	reduced, err := d.engine.AllReduce(ctx, &Tensor{
		Data:  float32sToBytes(payload),
		DType: "float32",
		Shape: []int64{2},
	})
	if err != nil {
		return 0, 0, fmt.Errorf("aggregate loss: %w", err)
	}

	values := bytesToFloat32s(reduced.Data)
	if len(values) < 2 {
		return 0, 0, fmt.Errorf("%w: aggregated loss payload invalid", errs.ErrInvalidState)
	}

	return float64(values[0]), int64(values[1]), nil
}

// SyncParameters sinkronisasi parameter model dari root ke semua worker.
func (d *DDPTrainer) SyncParameters(ctx context.Context, root uint32) error {
	if ctx == nil {
		return fmt.Errorf("%w: context must not be nil", errs.ErrInvalidArgument)
	}
	if d.worldSize <= 1 && d.engine == nil {
		return nil
	}
	if d.engine == nil {
		return fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	layout, err := newParameterLayout(d.model.Parameters())
	if err != nil {
		return err
	}
	payload, err := layout.captureValues()
	if err != nil {
		return err
	}

	result, err := d.engine.Broadcast(ctx, &Tensor{
		Data:  payload,
		DType: layout.dtype.String(),
		Shape: []int64{int64(layout.total)},
	}, root)
	if err != nil {
		return fmt.Errorf("broadcast parameters: %w", err)
	}
	if result == nil || result.DType != layout.dtype.String() || len(result.Data) != len(payload) {
		return fmt.Errorf("%w: parameter broadcast returned an inconsistent payload", errs.ErrInvalidState)
	}
	if err := layout.applyValues(result.Data); err != nil {
		return fmt.Errorf("apply broadcast parameters: %w", err)
	}
	return nil
}

// Rank mengembalikan rank worker saat ini.
func (d *DDPTrainer) Rank() uint32 {
	return d.rank
}

// WorldSize mengembalikan jumlah worker dalam world.
func (d *DDPTrainer) WorldSize() uint32 {
	return d.worldSize
}

// Sampler mengembalikan distributed sampler yang digunakan.
func (d *DDPTrainer) Sampler() *DistributedSampler {
	return d.dist
}

// float32ToBits mengonversi float32 ke uint32 bit representation.
func float32ToBits(f float32) uint32 {
	return math.Float32bits(f)
}

// bitsToFloat32 mengonversi uint32 bit representation kembali ke float32.
func bitsToFloat32(b uint32) float32 {
	return math.Float32frombits(b)
}
