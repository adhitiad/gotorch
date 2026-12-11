package compute

import (
	"context"
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// RemoteMatMulOperation adalah nama operasi wire untuk subset matmul
// float32 rank-2 contiguous yang didelegasikan RemoteBackend ke worker
// proses terpisah. RemoteMatMulF64Operation adalah padanannya untuk
// float64. Subset ini adalah satu-satunya yang diklaim backend remote;
// operasi lain selalu ditolak Supports dan jatuh ke fallback atau gagal
// eksplisit.
const RemoteMatMulOperation = "tensor.matmul.f32"

// RemoteMatMulF64Operation adalah nama operasi wire untuk matmul
// float64 rank-2 contiguous melalui RemoteBackend.
const RemoteMatMulF64Operation = "tensor.matmul.f64"

// RemoteBackend adalah Backend yang mendelegasikan matmul.float32
// rank-2 contiguous ke worker eksternal lewat adapterproto. Backend ini
// adalah titik kontrak bahasa-agnostik: worker boleh Go, Rust, atau
// bahasa lain yang berbicara protokol yang sama, selama lolos negosiasi
// polyglot. Backend tidak pernah dipilih registry bawaan secara diam-diam;
// aplikasi mendaftarkannya secara eksplisit.
//
// Fallback: bila panggilan remote gagal (transport, penolakan worker,
// timeout) dan backend fallback mendukung spesifikasi yang sama,
// Execute menjalankan fallback — untuk subset ini newline referensi
// Pure Go — sehingga hasil tetap benar. Penulisan output hanya terjadi
// setelah payload hasil diterima utuh, sehingga fallback menulis ulang
// buffer output yang sama secara lengkap. Fallback nil berarti
// kegagalan remote dikembalikan apa adanya.
type RemoteBackend struct {
	name     string
	client   *adapterproto.Client
	fallback Backend
}

// NewRemoteBackend membuat backend remote bernama name. Client wajib
// sudah dikonfigurasi dengan HostRequirements yang mencakup
// RemoteMatMulOperation; koneksi dibuat malas oleh client.
func NewRemoteBackend(name string, client *adapterproto.Client, fallback Backend) (*RemoteBackend, error) {
	if !validKernelName(name) {
		return nil, fmt.Errorf("%w: invalid remote backend name %q", errs.ErrInvalidArgument, name)
	}
	if client == nil {
		return nil, fmt.Errorf("%w: nil adapterproto client", errs.ErrInvalidArgument)
	}
	if fallback != nil && (isNilInterface(fallback) || strings.TrimSpace(fallback.Name()) == "" || !fallback.Kind().Valid()) {
		return nil, fmt.Errorf("%w: invalid fallback backend", errs.ErrInvalidArgument)
	}
	return &RemoteBackend{name: name, client: client, fallback: fallback}, nil
}

// Name mengembalikan nama backend remote.
func (b *RemoteBackend) Name() string { return b.name }

// Kind mengembalikan BackendRemoteProcess.
func (b *RemoteBackend) Kind() BackendKind { return BackendRemoteProcess }

// Supports melaporkan apakah backend remote dapat mengeksekusi
// spesifikasi ini: hanya matmul float32 rank-2 dengan input/output
// contiguous yang bentuknya konsisten.
func (b *RemoteBackend) Supports(spec KernelSpec, invocation Invocation) bool {
	if b == nil || b.client == nil {
		return false
	}
	return remoteMatMulShape(spec, invocation) != nil
}

type remoteMatMulDims struct{ m, k, n int64 }

// hostLittleEndian melaporkan apakah byte order host adalah
// little-endian. Payload tensor wire protokol v1 adalah byte storage
// apa adanya; di host big-endian byte tersebut harus ditolak
// (Supports false, fallback yang menangani) sampai konversi byte-order
// eksplisit ada. Semua platform yang didukung GoTorch adalah
// little-endian, jadi gerbang ini adalah pengaman spesifikasi, bukan
// jalur yang diharapkan pernah menolak di host yang didukung.
func hostLittleEndian() bool {
	var probe [2]byte
	binary.NativeEndian.PutUint16(probe[:], 1)
	return probe[0] == 1
}

func remoteMatMulShape(spec KernelSpec, invocation Invocation) *remoteMatMulDims {
	if !hostLittleEndian() {
		return nil
	}
	if spec.Operation != OpMatMul || spec.Layout != tensor.LayoutContiguous {
		return nil
	}
	if spec.DType != dtype.Float32 && spec.DType != dtype.Float64 {
		return nil
	}
	if len(invocation.Inputs) != 2 || len(invocation.Outputs) != 1 {
		return nil
	}
	a, second, out := invocation.Inputs[0], invocation.Inputs[1], invocation.Outputs[0]
	for _, arg := range []Argument{a, second, out} {
		if arg.Metadata.DType() != spec.DType || arg.Metadata.Layout() != tensor.LayoutContiguous {
			return nil
		}
		if !isContiguousStrides(arg.Metadata) {
			return nil
		}
	}
	aDims, bDims, oDims := a.Metadata.Shape().Dims(), second.Metadata.Shape().Dims(), out.Metadata.Shape().Dims()
	if len(aDims) != 2 || len(bDims) != 2 || len(oDims) != 2 {
		return nil
	}
	if aDims[1] != bDims[0] || oDims[0] != aDims[0] || oDims[1] != bDims[1] {
		return nil
	}
	// Matmul dengan dimensi nol menghasilkan output kosong; biarkan
	// fallback/reference yang menanganinya dengan semantik penuhnya.
	if aDims[0] <= 0 || aDims[1] <= 0 || bDims[1] <= 0 {
		return nil
	}
	return &remoteMatMulDims{m: aDims[0], k: aDims[1], n: bDims[1]}
}

func isContiguousStrides(meta tensor.Metadata) bool {
	want := adapterproto.ContiguousStrides(meta.Shape().Dims())
	got := meta.Strides()
	if len(got) != len(want) {
		return false
	}
	for i := range want {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

// Execute menjalankan matmul lewat worker remote, dengan fallback ke
// backend cadangan bila panggilan remote gagal dan fallback mendukung
// spesifikasi yang sama.
func (b *RemoteBackend) Execute(ctx context.Context, spec KernelSpec, invocation Invocation) error {
	if b == nil || b.client == nil {
		return fmt.Errorf("%w: nil remote backend", errs.ErrInvalidArgument)
	}
	if err := invocation.Validate(); err != nil {
		return err
	}
	if remoteMatMulShape(spec, invocation) == nil {
		return fmt.Errorf("%w: backend %q does not support %q", errs.ErrUnsupportedBackend, b.name, spec.Operation)
	}
	err := b.executeRemote(ctx, invocation)
	if err == nil {
		return nil
	}
	if ctx.Err() != nil {
		return err
	}
	if b.fallback != nil && b.fallback.Supports(spec, invocation) {
		return b.fallback.Execute(ctx, spec, invocation)
	}
	return err
}

func (b *RemoteBackend) executeRemote(ctx context.Context, invocation Invocation) error {
	payloads := make([]adapterproto.TensorPayload, 0, len(invocation.Inputs))
	for _, arg := range invocation.Inputs {
		data, err := readArgumentBytes(arg)
		if err != nil {
			return err
		}
		payloads = append(payloads, adapterproto.TensorPayload{
			Meta: adapterproto.TensorMeta{
				Shape:  arg.Metadata.Shape().Dims(),
				DType:  arg.Metadata.DType().String(),
				Layout: "contiguous",
			},
			Data: data,
		})
	}
	operation := RemoteMatMulOperation
	if invocation.Outputs[0].Metadata.DType() == dtype.Float64 {
		operation = RemoteMatMulF64Operation
	}
	outputs, err := b.client.Call(ctx, "", operation, payloads)
	if err != nil {
		return err
	}
	if len(outputs) != 1 {
		return fmt.Errorf("%w: remote worker returned %d outputs, want 1", errs.ErrInternal, len(outputs))
	}
	want := invocation.Outputs[0]
	outMeta := outputs[0].Meta
	if outMeta.DType != want.Metadata.DType().String() || outMeta.Layout != "" && outMeta.Layout != "contiguous" {
		return fmt.Errorf("%w: remote worker returned unexpected tensor metadata", errs.ErrInternal)
	}
	wantDims := want.Metadata.Shape().Dims()
	gotDims := outMeta.Shape
	if len(gotDims) != len(wantDims) {
		return fmt.Errorf("%w: remote worker output rank mismatch", errs.ErrInternal)
	}
	for i := range wantDims {
		if gotDims[i] != wantDims[i] {
			return fmt.Errorf("%w: remote worker output shape mismatch", errs.ErrInternal)
		}
	}
	if err := outputs[0].Validate(); err != nil {
		return err
	}
	// Hasil tulis parsial tanpa error adalah kegagalan, bukan sukses:
	// sisa output akan basi secara senyap. Cek jumlah byte seperti jalur
	// baca di readArgumentBytes.
	n, err := want.Storage.WriteAt(outputs[0].Data, want.Offset)
	if err != nil {
		return fmt.Errorf("write remote result: %w", err)
	}
	if n != len(outputs[0].Data) {
		return fmt.Errorf("%w: short write %d of %d bytes", errs.ErrInternal, n, len(outputs[0].Data))
	}
	return nil
}

func readArgumentBytes(arg Argument) ([]byte, error) {
	size, err := arg.Metadata.RequiredBytes()
	if err != nil {
		return nil, err
	}
	data := make([]byte, size)
	if size == 0 {
		return data, nil
	}
	n, err := arg.Storage.ReadAt(data, arg.Offset)
	if err != nil || int64(n) != size {
		if err == nil {
			err = fmt.Errorf("%w: short read", errs.ErrInternal)
		}
		return nil, fmt.Errorf("read remote input: %w", err)
	}
	return data, nil
}
