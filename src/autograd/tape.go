package autograd

import (
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

type graphNode struct {
	value         *tensor.Tensor
	grad          *tensor.Tensor
	requiresGrad  bool
	inputs        []int
	opName        string
	backward      BackwardFunc
	forward       ForwardFunc
	recompute     RecomputeFunc
	graphForward  GraphForwardFunc
	graphBackward GraphBackwardFunc
	// checkpointed menandai node activation checkpointing: output forward
	// tidak disimpan (value nil), dan akan di-recompute saat backward.
	checkpointed bool
}

// Tape owns an append-only computation graph and its gradient buffers.
// Graph nodes keep private tensor snapshots, so mutating the caller's original
// tensors cannot silently change values saved for backward.
type Tape struct {
	mu         sync.Mutex
	nodes      []*graphNode
	operations map[string]Operation
	busy       bool
	closed     bool
	// generation membedakan node antar-Reset: Variable lama yang menunjuk
	// id yang sudah didaur ulang ditolak, bukan diam-diam membaca node baru.
	generation uint64
	// borrowedOutputs menyimpan retain output op alih-alih salinan dalam;
	// hanya untuk jalur inferensi yang tidak akan memutasi output setelah
	// Apply (lihat SetBorrowedOutputs).
	borrowedOutputs bool
	// allocator, bila terpasang, dipakai untuk snapshot output op dan
	// staging gradien akhir agar aktivasi yang dipertahankan tape ikut
	// terbudget. Salinan internal sementara backward lainnya tetap heap.
	allocator storage.Allocator
}

// SetAllocator memasang allocator storage untuk snapshot output dan
// staging gradien tape. Nil melepas pemasangan (heap default).
func (t *Tape) SetAllocator(allocator storage.Allocator) {
	if t == nil {
		return
	}
	t.mu.Lock()
	t.allocator = allocator
	t.mu.Unlock()
}

// Allocator mengembalikan allocator tape saat ini, atau nil.
func (t *Tape) Allocator() storage.Allocator {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.allocator
}

// Variable is an immutable handle to one value in a Tape. It must not be copied
// by value; use the pointer returned by Tape.NewVariable or Tape.Apply.
type Variable struct {
	tape       *Tape
	id         int
	generation uint64
}

// newVariableLocked membuat handle untuk node id pada generasi tape saat ini.
// Pemanggil harus memegang t.mu.
func (t *Tape) newVariableLocked(id int) *Variable {
	return &Variable{tape: t, id: id, generation: t.generation}
}

// NewTape creates an independent graph and registers the built-in add, mul and
// sum operations. No global registry or mutable process-wide state is used.
func NewTape() *Tape {
	t := &Tape{operations: make(map[string]Operation, len(builtinOperationList))}
	for _, operation := range builtinOperationList {
		t.operations[operation.Name] = operation
	}
	return t
}

// NewVariable records an input/leaf value. The Tape stores a deep snapshot.
// Only float32 and float64 leaves may require gradients.
func (t *Tape) NewVariable(value *tensor.Tensor, requiresGrad bool) (*Variable, error) {
	if t == nil || value == nil {
		return nil, errs.ErrInvalidArgument
	}
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	if requiresGrad && !isDifferentiable(metadata.DType()) {
		return nil, fmt.Errorf("%w: gradients require float32 or float64, got %s", errs.ErrUnsupportedDType, metadata.DType())
	}
	snapshot, err := value.Copy()
	if err != nil {
		return nil, err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		_ = snapshot.Close()
		return nil, err
	}
	id := len(t.nodes)
	t.nodes = append(t.nodes, &graphNode{value: snapshot, requiresGrad: requiresGrad})
	return t.newVariableLocked(id), nil
}

// NewVariableBorrowed mencatat leaf yang menahan (retain) handle storage
// value alih-alih menyalin dalam (Copy seperti NewVariable). Hanya aman
// bila isi value tidak dimutasi selama tape hidup (forward inferensi
// dengan parameter stabil); tape melepaskan retain saat Close sama
// seperti jalur salinan. Nilai yang dibaca dari leaf selalu terkini
// terhadap storage yang sama.
func (t *Tape) NewVariableBorrowed(value *tensor.Tensor, requiresGrad bool) (*Variable, error) {
	if t == nil || value == nil {
		return nil, errs.ErrInvalidArgument
	}
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	if requiresGrad && !isDifferentiable(metadata.DType()) {
		return nil, fmt.Errorf("%w: gradients require float32 or float64, got %s", errs.ErrInvalidArgument, metadata.DType())
	}
	snapshot, err := value.Retain()
	if err != nil {
		return nil, err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		_ = snapshot.Close()
		return nil, err
	}
	id := len(t.nodes)
	t.nodes = append(t.nodes, &graphNode{value: snapshot, requiresGrad: requiresGrad})
	return t.newVariableLocked(id), nil
}

// RegisterOperation registers a custom differentiable operation on this Tape.
// Names are local to the Tape; duplicate and empty names are rejected.
func (t *Tape) RegisterOperation(operation Operation) error {
	if t == nil {
		return errs.ErrInvalidArgument
	}
	name := strings.TrimSpace(operation.Name)
	if name == "" || name != operation.Name || operation.Backward == nil {
		return errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		return err
	}
	if _, exists := t.operations[name]; exists {
		return errs.ErrOperationAlreadyRegistered
	}
	t.operations[name] = operation
	return nil
}

// Apply records the output of a registered operation and its parent Variables.
// output is snapshotted before the method returns. All parents must already
// exist on this Tape, which makes cycles impossible and preserves topological
// append order.
func (t *Tape) Apply(name string, inputs []*Variable, output *tensor.Tensor) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		return nil, err
	}
	operation, ok := t.operations[name]
	if !ok {
		return nil, fmt.Errorf("%w: operation %q is not registered", errs.ErrUnsupportedOperation, name)
	}
	return t.applyResolvedLocked(operation, inputs, output)
}

func (t *Tape) applyOperation(operation Operation, inputs []*Variable, output *tensor.Tensor) (*Variable, error) {
	if t == nil {
		return nil, errs.ErrInvalidArgument
	}
	name := strings.TrimSpace(operation.Name)
	if name == "" || name != operation.Name || operation.Backward == nil {
		return nil, errs.ErrInvalidArgument
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.mutableLocked(); err != nil {
		return nil, err
	}
	return t.applyResolvedLocked(operation, inputs, output)
}

func (t *Tape) applyResolvedLocked(operation Operation, inputs []*Variable, output *tensor.Tensor) (*Variable, error) {
	if output == nil || len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	outputMetadata, err := output.Metadata()
	if err != nil {
		return nil, err
	}
	name := operation.Name

	parentIDs := make([]int, len(inputs))
	requiresGrad := false
	for i, input := range inputs {
		if err := t.validateVariableLocked(input); err != nil {
			return nil, err
		}
		if input.id >= len(t.nodes) {
			return nil, errs.ErrInvalidState
		}
		parentIDs[i] = input.id
		parent := t.nodes[input.id]
		if parent.requiresGrad {
			requiresGrad = true
			parentMetadata, metaErr := parent.value.Metadata()
			if metaErr != nil {
				return nil, metaErr
			}
			if !isDifferentiable(parentMetadata.DType()) || parentMetadata.DType() != outputMetadata.DType() {
				return nil, fmt.Errorf("%w: operation %q mixes incompatible gradient dtypes", errs.ErrUnsupportedDType, name)
			}
		}
	}
	if requiresGrad && !isDifferentiable(outputMetadata.DType()) {
		return nil, fmt.Errorf("%w: output dtype %s is not differentiable", errs.ErrUnsupportedDType, outputMetadata.DType())
	}

	snapshot, err := t.snapshotOutputLocked(output)
	if err != nil {
		return nil, err
	}
	id := len(t.nodes)
	t.nodes = append(t.nodes, &graphNode{
		value:         snapshot,
		requiresGrad:  requiresGrad,
		inputs:        parentIDs,
		opName:        name,
		backward:      operation.Backward,
		forward:       operation.Forward,
		recompute:     operation.Recompute,
		graphForward:  operation.GraphForward,
		graphBackward: operation.GraphBackward,
	})
	return t.newVariableLocked(id), nil
}

// snapshotOutputLocked mengambil kepemilikan nilai node dari output op:
// salinan dalam secara default, atau retain handle pada mode borrowedOutputs.
func (t *Tape) snapshotOutputLocked(output *tensor.Tensor) (*tensor.Tensor, error) {
	if t.borrowedOutputs {
		return output.Retain()
	}
	return output.CopyWithAllocator(t.allocator)
}

// Value returns an independent copy of the Variable's forward value.
func (v *Variable) Value() (*tensor.Tensor, error) {
	if v == nil || v.tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	v.tape.mu.Lock()
	defer v.tape.mu.Unlock()
	if err := v.tape.validateVariableLocked(v); err != nil {
		return nil, err
	}
	return v.tape.nodes[v.id].value.Copy()
}

// Metadata returns the immutable descriptor of the Variable's forward value
// without copying the value tensor. The descriptor is a read-only snapshot
// (shape, strides, dtype, layout) that stays valid after the call returns;
// prefer it over Value() when only shape or dtype is needed.
func (v *Variable) Metadata() (tensor.Metadata, error) {
	if v == nil || v.tape == nil {
		return tensor.Metadata{}, errs.ErrInvalidArgument
	}
	v.tape.mu.Lock()
	defer v.tape.mu.Unlock()
	if err := v.tape.validateVariableLocked(v); err != nil {
		return tensor.Metadata{}, err
	}
	return v.tape.nodes[v.id].value.Metadata()
}

// Grad returns an independent copy of the accumulated gradient. It returns
// errs.ErrNoGradient before the first successful Backward or after ZeroGrad.
func (v *Variable) Grad() (*tensor.Tensor, error) {
	if v == nil || v.tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	v.tape.mu.Lock()
	defer v.tape.mu.Unlock()
	if err := v.tape.validateVariableLocked(v); err != nil {
		return nil, err
	}
	gradient := v.tape.nodes[v.id].grad
	if gradient == nil {
		return nil, errs.ErrNoGradient
	}
	return gradient.Copy()
}

// SetGrad replaces the accumulated gradient for this Variable. On
// success it takes ownership of grad and closes any previously stored
// gradient, reporting that close error if any. It rejects a gradient
// whose shape/dtype signature differs from the variable value and
// cannot run while the Tape is busy (Backward/JVP in flight). On
// rejection the caller retains ownership of grad. This is used by
// gradient clipping and other post-backward gradient modifications.
func (v *Variable) SetGrad(grad *tensor.Tensor) error {
	if v == nil || v.tape == nil || grad == nil {
		return errs.ErrInvalidArgument
	}
	v.tape.mu.Lock()
	defer v.tape.mu.Unlock()
	if err := v.tape.validateVariableLocked(v); err != nil {
		return err
	}
	if err := v.tape.mutableLocked(); err != nil {
		return err
	}
	node := v.tape.nodes[v.id]
	if !sameSignature(grad, node.value) {
		return errs.ErrGradientShapeMismatch
	}
	var closeErr error
	if node.grad != nil {
		closeErr = node.grad.Close()
	}
	node.grad = grad
	return closeErr
}

// RequiresGrad reports whether this Variable participates in reverse-mode AD.
func (v *Variable) RequiresGrad() bool {
	if v == nil || v.tape == nil {
		return false
	}
	v.tape.mu.Lock()
	defer v.tape.mu.Unlock()
	if v.tape.validateVariableLocked(v) != nil {
		return false
	}
	return v.tape.nodes[v.id].requiresGrad
}

// Detach returns a new leaf Variable on the same Tape with a copied value and
// requiresGrad=false. The detached Variable shares no graph history with v;
// backward through it does not propagate to v's parents.
func (v *Variable) Detach() (*Variable, error) {
	if v == nil || v.tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	v.tape.mu.Lock()
	defer v.tape.mu.Unlock()
	if err := v.tape.validateVariableLocked(v); err != nil {
		return nil, err
	}
	snapshot, err := v.tape.nodes[v.id].value.Copy()
	if err != nil {
		return nil, err
	}
	if err := v.tape.mutableLocked(); err != nil {
		_ = snapshot.Close()
		return nil, err
	}
	id := len(v.tape.nodes)
	v.tape.nodes = append(v.tape.nodes, &graphNode{value: snapshot, requiresGrad: false})
	return v.tape.newVariableLocked(id), nil
}
