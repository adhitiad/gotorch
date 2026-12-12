package autograd

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// gradientGraph membangun graf gradien pada tape baru g untuk target scalar.
// Setiap node primal menjadi leaf di g dengan requiresGrad yang sama, lalu
// backward rule dijalankan sebagai operasi tape (GraphBackward). Hasilnya
// adalah map gradien per node primal beserta leaf map untuk membaca gradien.
func (t *Tape) gradientGraph(ctx context.Context, target *Variable) (g *Tape, gradients map[int]*Variable, leaves map[int]*Variable, err error) {
	if t == nil || nilContext(ctx) || target == nil {
		return nil, nil, nil, errs.ErrInvalidArgument
	}
	t.mu.Lock()
	if err := t.mutableLocked(); err != nil {
		t.mu.Unlock()
		return nil, nil, nil, err
	}
	if err := t.validateVariableLocked(target); err != nil {
		t.mu.Unlock()
		return nil, nil, nil, err
	}
	targetNode := t.nodes[target.id]
	if !targetNode.requiresGrad {
		t.mu.Unlock()
		return nil, nil, nil, errs.ErrNoGradient
	}
	t.busy = true
	nodes := append([]*graphNode(nil), t.nodes[:target.id+1]...)
	t.mu.Unlock()
	defer t.finishBackward()

	if err := ctx.Err(); err != nil {
		return nil, nil, nil, err
	}
	g = NewTape()
	leaves = make(map[int]*Variable, len(nodes))
	// Replay forward graph pada g agar node antara tetap terhubung ke leaf
	// primal; tanpa ini jalur lewat node antara hilang dari turunan kedua.
	for id := 0; id <= target.id; id++ {
		node := nodes[id]
		if len(node.inputs) == 0 {
			leaf, err := g.NewVariable(node.value, node.requiresGrad)
			if err != nil {
				_ = g.Close()
				return nil, nil, nil, err
			}
			leaves[id] = leaf
			continue
		}
		if node.graphForward == nil {
			_ = g.Close()
			return nil, nil, nil, fmt.Errorf("%w: operation %q does not support graph-of-backward forward replay", errs.ErrUnsupportedOperation, node.opName)
		}
		inputVariables := make([]*Variable, len(node.inputs))
		for i, parentID := range node.inputs {
			inputVariables[i] = leaves[parentID]
		}
		replayed, err := node.graphForward(g, inputVariables)
		if err != nil {
			_ = g.Close()
			return nil, nil, nil, fmt.Errorf("autograd: graph forward %s: %w", node.opName, err)
		}
		leaves[id] = replayed
	}
	seedValue, err := onesLike(targetNode.value)
	if err != nil {
		_ = g.Close()
		return nil, nil, nil, err
	}
	seed, err := g.NewVariable(seedValue, false)
	_ = seedValue.Close()
	if err != nil {
		_ = g.Close()
		return nil, nil, nil, err
	}
	gradients = map[int]*Variable{target.id: seed}
	for id := target.id; id >= 0; id-- {
		if err := ctx.Err(); err != nil {
			_ = g.Close()
			return nil, nil, nil, err
		}
		upstream := gradients[id]
		if upstream == nil {
			continue
		}
		node := nodes[id]
		if len(node.inputs) == 0 {
			continue
		}
		if node.graphBackward == nil {
			_ = g.Close()
			return nil, nil, nil, fmt.Errorf("%w: operation %q does not support graph-of-backward", errs.ErrUnsupportedOperation, node.opName)
		}
		inputVariables := make([]*Variable, len(node.inputs))
		for i, parentID := range node.inputs {
			inputVariables[i] = leaves[parentID]
		}
		contributions, err := node.graphBackward(g, upstream, inputVariables)
		if err != nil {
			_ = g.Close()
			return nil, nil, nil, fmt.Errorf("autograd: graph backward %s: %w", node.opName, err)
		}
		if len(contributions) != len(node.inputs) {
			_ = g.Close()
			return nil, nil, nil, fmt.Errorf("%w: operation %q returned %d graph gradients for %d inputs", errs.ErrInvalidArgument, node.opName, len(contributions), len(node.inputs))
		}
		for i, contribution := range contributions {
			parentID := node.inputs[i]
			if !nodes[parentID].requiresGrad {
				continue
			}
			if contribution == nil {
				_ = g.Close()
				return nil, nil, nil, fmt.Errorf("%w: operation %q returned no graph gradient for input %d", errs.ErrGradientShapeMismatch, node.opName, i)
			}
			if existing := gradients[parentID]; existing != nil {
				combined, err := g.Add(existing, contribution)
				if err != nil {
					_ = g.Close()
					return nil, nil, nil, err
				}
				gradients[parentID] = combined
			} else {
				gradients[parentID] = contribution
			}
		}
	}
	return g, gradients, leaves, nil
}

// Hessian menghitung matriks Hessian dari target scalar terhadap wrt memakai
// graph-of-backward. Setiap baris dihitung dengan satu backward pada graf
// gradien yang dibangun sekali. Operasi primal yang tidak punya GraphBackward
// ditolak dengan errs.ErrUnsupportedOperation.
func (t *Tape) Hessian(ctx context.Context, target, wrt *Variable) (*tensor.Tensor, error) {
	if target == nil || wrt == nil || target.tape != t || wrt.tape != t {
		return nil, errs.ErrInvalidArgument
	}
	targetValue, err := target.Value()
	if err != nil {
		return nil, err
	}
	targetMeta, err := targetValue.Metadata()
	_ = targetValue.Close()
	if err != nil {
		return nil, err
	}
	if targetMeta.Shape().Rank() != 0 {
		return nil, fmt.Errorf("%w: hessian target must be a rank-zero scalar", errs.ErrInvalidShape)
	}
	g, gradients, leaves, err := t.gradientGraph(ctx, target)
	if err != nil {
		return nil, err
	}
	defer g.Close()
	gradient := gradients[wrt.id]
	if gradient == nil {
		return nil, errs.ErrNoGradient
	}
	wrtValue, err := wrt.Value()
	if err != nil {
		return nil, err
	}
	defer wrtValue.Close()
	meta, err := wrtValue.Metadata()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	n, err := meta.Numel()
	if err != nil {
		return nil, err
	}
	if n > int64(^uint(0)>>1) {
		return nil, errs.ErrShapeOverflow
	}
	if n > 0 && n > math.MaxInt64/n {
		return nil, errs.ErrShapeOverflow
	}
	if n > 0 && n > (storage.MaxAllocationBytes/8)/n {
		return nil, fmt.Errorf("%w: hessian element count for %d variables exceeds allocation limit", errs.ErrResourceExhausted, n)
	}
	size := int(n)
	if !gradient.RequiresGrad() {
		return numberTensor(meta.DType(), make([]float64, size*size), int64(size), int64(size))
	}
	out := make([]float64, size*size)
	seed := make([]float64, size)
	for i := 0; i < size; i++ {
		for j := range seed {
			seed[j] = 0
		}
		seed[i] = 1
		seedTensor, err := numberTensor(meta.DType(), seed, dims...)
		if err != nil {
			return nil, err
		}
		err = g.BackwardWithGradient(ctx, gradient, seedTensor)
		_ = seedTensor.Close()
		if err != nil {
			return nil, err
		}
		row, err := leaves[wrt.id].Grad()
		if err != nil {
			return nil, err
		}
		rowValues, _, _, err := readNumbers(row)
		_ = row.Close()
		if err != nil {
			return nil, err
		}
		if len(rowValues) != size {
			return nil, errs.ErrGradientShapeMismatch
		}
		copy(out[i*size:(i+1)*size], rowValues)
		if err := g.ZeroGrad(); err != nil {
			return nil, err
		}
	}
	return numberTensor(meta.DType(), out, int64(size), int64(size))
}

// HessianVectorProduct menghitung H*v tanpa membentuk Hessian penuh.
func (t *Tape) HessianVectorProduct(ctx context.Context, target, wrt *Variable, vector *tensor.Tensor) (*tensor.Tensor, error) {
	if target == nil || wrt == nil || vector == nil || target.tape != t || wrt.tape != t {
		return nil, errs.ErrInvalidArgument
	}
	g, gradients, leaves, err := t.gradientGraph(ctx, target)
	if err != nil {
		return nil, err
	}
	defer g.Close()
	gradient := gradients[wrt.id]
	if gradient == nil {
		return nil, errs.ErrNoGradient
	}
	wrtValue, err := wrt.Value()
	if err != nil {
		return nil, err
	}
	defer wrtValue.Close()
	if !sameSignature(vector, wrtValue) {
		return nil, errs.ErrGradientShapeMismatch
	}
	if !gradient.RequiresGrad() {
		meta, err := wrtValue.Metadata()
		if err != nil {
			return nil, err
		}
		dims := meta.Shape().Dims()
		n, err := checkedNumel(dims)
		if err != nil {
			return nil, err
		}
		return numberTensor(meta.DType(), make([]float64, n), dims...)
	}
	seed, err := vector.Copy()
	if err != nil {
		return nil, err
	}
	defer seed.Close()
	if err := g.BackwardWithGradient(ctx, gradient, seed); err != nil {
		return nil, err
	}
	product, err := leaves[wrt.id].Grad()
	if err != nil {
		return nil, err
	}
	defer product.Close()
	return product.Copy()
}
