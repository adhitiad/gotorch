package adapterproto

import (
	"context"

	"github.com/adhitiad/gotorch/src/observability"
)

// tenantAndCorrelation membaca tenant dan correlation ID dari konteks
// observability TASK_21 yang sudah menjadi sumber kebenaran propagasi
// lintas proses. Adapterproto tidak membuat sistem konteks kedua:
// pemanggil yang ingin tenant/correlation terbawa cukup memasang
// observability.WithCorrelation, persis seperti gateway worker executor.
//
// Nilai yang dikembalikan adalah salinan yang sudah divalidasi oleh
// observability.WithCorrelation pada saat pemasangan; validasi token
// protokol tetap diterapkan pemanggil sebelum pengiriman sebagai
// pertahanan berlapis.
func tenantAndCorrelation(ctx context.Context) (tenantID, correlationID string) {
	corr := observability.CorrelationFromContext(ctx)
	return corr.TenantID, corr.CorrelationID
}
