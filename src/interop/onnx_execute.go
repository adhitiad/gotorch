// Package interop menyediakan eksekusi graf ONNX terkuantisasi untuk TASK_14
// (P18). File ini mengimplementasikan T14.5: pemisahan parser ONNX dari
// executable graph loader, executor node-by-node yang digerakkan oleh
// registry operator tertutup (onnx_registry.go), dan jalur QDQ
// (QuantizeLinear/DequantizeLinear) dengan validasi skala, titik nol, sumbu,
// signedness, pembulatan, dan saturasi.
//
// Eksekusi dilakukan oleh Go murni melalui paket compute; tidak ada runtime
// ONNX eksternal, Python, CGo, atau Rust yang dipanggil.
package interop

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ONNXExecutor mengeksekusi graf ONNX yang sudah diurai dan divalidasi.
// Nilai intermediate disimpan dalam toko nilai yang diindeks nama.
//
// Kontrak kepemilikan dan lifecycle (lihat docs/runtime/ONNX_EXECUTOR_LIFECYCLE.md):
//   - Executor meminjam model; pemanggil tetap memiliki tensor initializer
//     di dalam model dan wajib menjaganya tetap valid selama executor hidup.
//   - Setiap Run memakai toko nilai baru: handle retained dari input dan
//     initializer pemanggil ditutup pada akhir Run (sukses atau gagal),
//     sehingga tidak ada state atau handle yang tertinggal antar-Run.
//   - Tensor output yang dikembalikan adalah handle retained milik
//     pemanggil; pemanggil wajib menutupnya. Executor tidak menutupnya.
//   - Run aman dipanggil bersamaan dari banyak goroutine, tetapi eksekusi
//     diserialisasi oleh mutex internal (single-flight).
//   - Close bersifat terminal dan idempotent; Run setelah Close gagal
//     dengan ErrInvalidState.
//   - Bila backend yang diberikan pemanggil tidak mendukung invokasi
//     konkret sebuah node (mis. MatMul batched rank>=3 pada backend yang
//     hanya mendukung rank-2), executor jatuh ke backend referensi Pure
//     Go internal secara eksplisit; setiap fallback dihitung dan dapat
//     dibaca lewat FallbackCount. Kegagalan eksekusi runtime tidak pernah
//     diulang diam-diam pada backend lain.
type ONNXExecutor struct {
	mu        sync.Mutex
	model     *ONNXModel
	backend   compute.Backend
	fallback  compute.Backend
	fallbacks atomic.Int64
	values    map[string]*tensor.Tensor
	limits    ONNXLimits
	closed    bool
}

// FallbackCount melaporkan berapa kali eksekusi node dialihkan ke backend
// referensi internal karena backend utama tidak mendukung invokasi konkret
// tersebut. Nilainya hanya bertambah sebelum eksekusi fallback dimulai;
// kegagalan fallback dilaporkan sebagai error dari Run.
func (e *ONNXExecutor) FallbackCount() int64 {
	if e == nil {
		return 0
	}
	return e.fallbacks.Load()
}

// runCompute menjalankan satu kernel compute pada backend utama bila
// mendukung invokasi konkret tersebut; selain itu, bila backend utama bukan
// referensi dan backend referensi internal mendukungnya, menjalankan
// fallback referensi secara eksplisit. Bila tidak ada yang mendukung,
// jalur akhir memanggil backend utama sehingga error kanonik
// ErrUnsupportedBackend dari compute.Run yang diteruskan apa adanya.
func (e *ONNXExecutor) runCompute(ctx context.Context, spec compute.KernelSpec, invocation compute.Invocation) error {
	if e.backend.Supports(spec, invocation) {
		return compute.Run(ctx, e.backend, spec, invocation)
	}
	if e.backend.Kind() != compute.BackendReference && e.fallback != nil && e.fallback.Supports(spec, invocation) {
		e.fallbacks.Add(1)
		if err := compute.Run(ctx, e.fallback, spec, invocation); err != nil {
			return fmt.Errorf("backend %q tidak mendukung %q; fallback referensi %q gagal: %w", e.backend.Name(), spec.Operation, e.fallback.Name(), err)
		}
		return nil
	}
	return compute.Run(ctx, e.backend, spec, invocation)
}

// NewONNXExecutor membuat executor untuk model ONNX yang diberikan.
// Bentuk dinamis yang dideklarasikan (dimensi negatif pada input/output
// yang diketahui) ditolak secara eksplisit: executor hanya menjalankan
// graf statis yang bentuknya dapat diverifikasi dari tensor konkret.
// Model dipinjam apa adanya (tidak di-clone): pemanggil wajib menjaga
// model dan tensor initializer di dalamnya tetap valid dan tidak berubah
// selama executor masih dipakai.
func NewONNXExecutor(model *ONNXModel, backend compute.Backend) (*ONNXExecutor, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	if backend == nil {
		return nil, fmt.Errorf("%w: nil compute backend", errs.ErrInvalidArgument)
	}
	for _, info := range model.Inputs {
		if err := validateStaticDeclaredShape(info); err != nil {
			return nil, err
		}
	}
	for _, info := range model.Outputs {
		if err := validateStaticDeclaredShape(info); err != nil {
			return nil, err
		}
	}
	// Validasi SSA terfokus juga untuk model hasil builder yang
	// belum pernah melewati validateONNXModel: tidak ada nama nilai
	// (input/initializer/output node) yang didefinisikan ulang.
	// Tanpa ini Run menimpa entri values lama tanpa menutup retain-
	// nya (jalur compute) atau menulis ke tensor input pemanggil
	// (jalur QOp) (regresi D1-3). Validasi penuh lain (operator tak
	// dikenal, input tak terdefinisi) tetap terjadi di Run seperti
	// sebelumnya agar timing error lama tidak berubah.
	if err := validateONNXSSADefinitions(model); err != nil {
		return nil, err
	}
	return &ONNXExecutor{
		model:    model,
		backend:  backend,
		fallback: compute.NewReferenceCPUBackendWithWorkers(runtime.GOMAXPROCS(0)),
		values:   make(map[string]*tensor.Tensor),
		limits:   model.limitsSnapshot(),
	}, nil
}

// validateONNXSSADefinitions menolak nama nilai yang didefinisikan
// lebih dari sekali di antara input graf, initializer, dan output
// node (kontrak SSA ONNX), tanpa menjalankan validasi graf penuh.
func validateONNXSSADefinitions(model *ONNXModel) error {
	produced := make(map[string]struct{}, len(model.Inputs)+len(model.Nodes))
	for _, info := range model.Inputs {
		if _, duplicate := produced[info.Name]; duplicate {
			return fmt.Errorf("%w: duplicate ONNX graph value %q", errs.ErrInvalidSerialization, info.Name)
		}
		produced[info.Name] = struct{}{}
	}
	for name := range model.initializerSnapshot() {
		if _, duplicate := produced[name]; duplicate {
			return fmt.Errorf("%w: initializer %q redefines a graph input", errs.ErrInvalidSerialization, name)
		}
		produced[name] = struct{}{}
	}
	for _, node := range model.Nodes {
		for _, output := range node.Outputs {
			if output == "" {
				continue
			}
			if _, duplicate := produced[output]; duplicate {
				return fmt.Errorf("%w: operator %q redefines %q", errs.ErrInvalidSerialization, node.OpType, output)
			}
			produced[output] = struct{}{}
		}
	}
	return nil
}

// validateStaticDeclaredShape menolak dimensi dinamis (negatif) pada
// deklarasi bentuk yang diketahui.
func validateStaticDeclaredShape(info ONNXValueInfo) error {
	if !info.ShapeKnown {
		return nil
	}
	for _, dim := range info.Shape {
		if dim < 0 {
			return fmt.Errorf("%w: ONNX %q has dynamic dimension %d; dynamic shapes are not executable", errs.ErrUnsupportedOperation, info.Name, dim)
		}
	}
	return nil
}

// Run mengeksekusi graf dengan tensor input yang diberikan dan mengembalikan
// tensor output. Pemanggil bertanggung jawab menutup tensor output yang
// dikembalikan; executor menutup semua handle retained dan intermediate
// miliknya sendiri sebelum Run kembali, pada jalur sukses maupun gagal.
func (e *ONNXExecutor) Run(ctx context.Context, inputs map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil ONNX executor", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if inputs == nil {
		inputs = make(map[string]*tensor.Tensor)
	}

	// Serialisasi eksekusi: e.values adalah state per-run yang sama untuk
	// semua node, dan Close tidak boleh berjalan di tengah Run.
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.closed {
		return nil, fmt.Errorf("%w: ONNX executor sudah ditutup", errs.ErrInvalidState)
	}
	if e.model == nil {
		return nil, fmt.Errorf("%w: ONNX executor has no model (zero value)", errs.ErrInvalidState)
	}

	// Toko nilai per-run yang baru: tidak ada nilai dari eksekusi sebelumnya
	// yang dapat terbawa. Cleanup menutup setiap handle di toko ini tepat
	// satu kali pada semua jalur keluar dari Run; handle output yang
	// dikembalikan adalah Retain terpisah sehingga tetap hidup setelah
	// cleanup menutup handle lokal executor.
	values := make(map[string]*tensor.Tensor)
	e.values = values
	defer func() {
		for _, t := range values {
			_ = t.Close()
		}
	}()

	// Inisialisasi nilai dengan input graf. Handle hasil Retain disimpan:
	// executor menutup handle retained ini di Close, sedangkan handle asli
	// tetap milik pemanggil.
	for _, input := range e.model.Inputs {
		t, ok := inputs[input.Name]
		if !ok {
			return nil, fmt.Errorf("%w: input graf %q tidak disediakan", errs.ErrInvalidArgument, input.Name)
		}
		if t == nil {
			return nil, fmt.Errorf("%w: input graf %q adalah nil", errs.ErrInvalidArgument, input.Name)
		}
		retained, err := t.Retain()
		if err != nil {
			return nil, fmt.Errorf("retain input %q: %w", input.Name, err)
		}
		e.values[input.Name] = retained
	}

	// Inisialisasi nilai dengan initializer (bobot konstan). Snapshot
	// di bawah read-lock model agar tidak berbalapan dengan Close
	// konkuren pada map yang sama.
	for name, init := range e.model.initializerSnapshot() {
		if _, exists := e.values[name]; !exists {
			retained, err := init.Retain()
			if err != nil {
				return nil, fmt.Errorf("retain initializer %q: %w", name, err)
			}
			e.values[name] = retained
		}
	}

	// Eksekusi node dalam urutan graf (node ONNX sudah dalam urutan topologis).
	for _, node := range e.model.Nodes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := e.executeNode(ctx, &node); err != nil {
			return nil, fmt.Errorf("node %q (op %q): %w", node.Name, node.OpType, err)
		}
	}

	// Kumpulkan output graf sebagai handle retained milik pemanggil.
	// Handle lokal executor di toko nilai ditutup oleh cleanup di atas
	// sebelum Run kembali, sedangkan handle retained ini tetap valid
	// sampai pemanggil menutupnya sendiri.
	outputs := make(map[string]*tensor.Tensor, len(e.model.Outputs))
	closeRetainedOutputs := func() {
		for _, retained := range outputs {
			_ = retained.Close()
		}
	}
	for _, output := range e.model.Outputs {
		t, ok := e.values[output.Name]
		if !ok {
			closeRetainedOutputs()
			return nil, fmt.Errorf("%w: output graf %q tidak dihasilkan oleh graf", errs.ErrInternal, output.Name)
		}
		retained, err := t.Retain()
		if err != nil {
			closeRetainedOutputs()
			return nil, fmt.Errorf("retain output %q: %w", output.Name, err)
		}
		outputs[output.Name] = retained
	}
	return outputs, nil
}

// Close menandai executor tidak dapat dipakai lagi dan melepaskan semua
// nilai yang masih dimiliki executor. Nilai per-run sudah dibersihkan oleh
// setiap Run, sehingga Close pada executor yang menganggur tidak menutup
// apa pun. Tensor output yang sudah dikembalikan ke pemanggil tidak
// terdampak Close dan tetap menjadi tanggung jawab pemanggil. Close
// bersifat idempotent; Run setelah Close gagal dengan ErrInvalidState.
func (e *ONNXExecutor) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil
	}
	e.closed = true
	values := e.values
	e.values = make(map[string]*tensor.Tensor)
	e.mu.Unlock()

	var closeErr error
	for name, t := range values {
		if err := t.Close(); err != nil {
			closeErr = errors.Join(closeErr, fmt.Errorf("close value %q: %w", name, err))
		}
	}
	return closeErr
}
