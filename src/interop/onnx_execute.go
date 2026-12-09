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
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ONNXExecutor mengeksekusi graf ONNX yang sudah diurai dan divalidasi.
// Nilai intermediate disimpan dalam toko nilai yang diindeks nama.
type ONNXExecutor struct {
	mu      sync.Mutex
	model   *ONNXModel
	backend compute.Backend
	values  map[string]*tensor.Tensor
	limits  ONNXLimits
}

// NewONNXExecutor membuat executor untuk model ONNX yang diberikan.
// Bentuk dinamis yang dideklarasikan (dimensi negatif pada input/output
// yang diketahui) ditolak secara eksplisit: executor hanya menjalankan
// graf statis yang bentuknya dapat diverifikasi dari tensor konkret.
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
	return &ONNXExecutor{
		model:   model,
		backend: backend,
		values:  make(map[string]*tensor.Tensor),
		limits:  model.limits,
	}, nil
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
// dikembalikan.
func (e *ONNXExecutor) Run(ctx context.Context, inputs map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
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

	// Inisialisasi nilai dengan input graf. Handle hasil Retain disimpan:
	// executor menutup handle retained ini di Close, sedangkan handle asli
	// tetap milik pemanggil.
	for _, input := range e.model.Inputs {
		t, ok := inputs[input.Name]
		if !ok {
			return nil, fmt.Errorf("%w: input graf %q tidak disediakan", errs.ErrInvalidArgument, input.Name)
		}
		retained, err := t.Retain()
		if err != nil {
			return nil, fmt.Errorf("retain input %q: %w", input.Name, err)
		}
		e.values[input.Name] = retained
	}

	// Inisialisasi nilai dengan initializer (bobot konstan).
	for name, init := range e.model.initializers {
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

	// Kumpulkan output graf.
	outputs := make(map[string]*tensor.Tensor, len(e.model.Outputs))
	for _, output := range e.model.Outputs {
		t, ok := e.values[output.Name]
		if !ok {
			return nil, fmt.Errorf("%w: output graf %q tidak dihasilkan oleh graf", errs.ErrInternal, output.Name)
		}
		outputs[output.Name] = t
	}
	return outputs, nil
}

// Close melepaskan semua nilai intermediate yang dimiliki executor. Input dan
// initializer yang dipinjam dari pemanggil ditutup kembali melalui Retain yang
// dilakukan saat NewONNXExecutor, sehingga pemanggil tetap bertanggung jawab
// menutup salinan asli mereka.
func (e *ONNXExecutor) Close() error {
	e.mu.Lock()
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
