package distributed

import "context"

// CollectiveExecutor adalah kontrak operasi kolektif yang dapat dijalankan
// secara lokal (CollectiveEngine) atau melalui transport jaringan
// (NetworkCollectiveEngine).
type CollectiveExecutor interface {
	// Broadcast mengirim tensor dari root ke semua rank.
	Broadcast(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error)
	// AllReduce menjumlahkan tensor dari semua rank secara elementwise.
	AllReduce(ctx context.Context, tensor *Tensor) (*Tensor, error)
	// AllGather menggabungkan tensor semua rank menurut urutan rank.
	AllGather(ctx context.Context, tensor *Tensor) (*Tensor, error)
	// ReduceScatter menjumlahkan tensor semua rank lalu mengembalikan bagian rank ini.
	ReduceScatter(ctx context.Context, tensor *Tensor) (*Tensor, error)
	// Reduce menjumlahkan tensor semua rank; hanya root yang menerima hasil.
	Reduce(ctx context.Context, tensor *Tensor, root uint32) (*Tensor, error)
	// Barrier menunggu semua rank mencapai titik yang sama.
	Barrier(ctx context.Context) error
}

var (
	_ CollectiveExecutor = (*CollectiveEngine)(nil)
	_ CollectiveExecutor = (*NetworkCollectiveEngine)(nil)
)
