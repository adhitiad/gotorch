// Package autograd provides tape-based automatic differentiation for GoTorch tensors.
package autograd

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ApplyCheckpoint mencatat output operasi dengan activation checkpointing.
// Seperti Apply, output still dihitung dan tersedia untuk operasi downstream,
// tetapi node ditandai checkpointed. Saat backward, output forward akan
// di-recompute dari input menggunakan forward function operasi, bukan diambil
// dari nilai forward yang tersimpan. Ini menghemat memori activation dengan
// harga komputasi forward tambahan selama backward.
//
// Semua aturan validasi yang sama dengan Apply berlaku: nama operasi harus
// terdaftar, input harus valid, dan dtype harus kompatibel.
func (t *Tape) ApplyCheckpoint(name string, inputs []*Variable, output *tensor.Tensor) (*Variable, error) {
	if t == nil || output == nil || len(inputs) == 0 {
		return nil, errs.ErrInvalidArgument
	}
	outputMetadata, err := output.Metadata()
	if err != nil {
		return nil, err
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

	snapshot, err := output.Copy()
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
		checkpointed:  true,
	})
	return &Variable{tape: t, id: id}, nil
}
