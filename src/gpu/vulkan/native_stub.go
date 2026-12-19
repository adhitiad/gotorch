//go:build !windows || !gotorch_vulkan

package vulkan

import (
	"context"
)

// stubBackend menolak setiap operasi fisik. Ia ada agar paket tetap
// terkompilasi dan Available() melaporkan false di platform/tag lain, tanpa
// pernah mengklaim eksekusi hardware.
type stubBackend struct{}

func newNativeBackend() nativeBackend { return &stubBackend{} }

// probeAvailable selalu false pada stub: tidak ada runtime Vulkan fisik yang
// dapat dideteksi di platform/build tag ini.
func probeAvailable() bool { return false }

func unsupported(op string) error {
	return errUnsupportedBackendOp(op)
}

func (b *stubBackend) Init(ctx context.Context) error {
	return unsupported("Init")
}

func (b *stubBackend) Props() deviceProps { return deviceProps{} }

func (b *stubBackend) AllocBuffer(ctx context.Context, size int64) (*nativeBuffer, error) {
	return nil, unsupported("AllocBuffer")
}

func (b *stubBackend) FreeBuffer(ctx context.Context, buf *nativeBuffer) {
	// Tidak ada resource yang dialokasikan pada stub.
}

func (b *stubBackend) RunCompute(ctx context.Context, spirv []byte, local, groups [3]uint32, bindings []*nativeBuffer) error {
	return unsupported("RunCompute")
}

func (b *stubBackend) bufferWriteRange(ctx context.Context, nb *nativeBuffer, off int64, p []byte) error {
	return unsupported("bufferWriteRange")
}

func (b *stubBackend) bufferReadRange(ctx context.Context, nb *nativeBuffer, off int64, p []byte) (int, error) {
	return 0, unsupported("bufferReadRange")
}

func (b *stubBackend) Synchronize(ctx context.Context) error { return nil }

func (b *stubBackend) Destroy() {}
