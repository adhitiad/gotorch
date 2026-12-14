package nn

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Context mengikat satu Tape dengan variabel parameter yang dipakai pada langkah
// forward/backward tersebut. Satu Context dipakai untuk satu siklus pelatihan.
type Context struct {
	Tape      *autograd.Tape
	mu        sync.Mutex
	variables map[*Parameter]*autograd.Variable

	budget    *memory.Budget
	allocator storage.Allocator
	// borrowLeaves membuat leaf parameter lewat retain, bukan Copy:
	// hanya untuk forward inferensi yang parameternya stabil selama
	// forward (lihat NewContextWithBorrowedLeaves).
	borrowLeaves bool
}

// NewContext membuat Context untuk tape yang diberikan.
func NewContext(tape *autograd.Tape) (*Context, error) {
	if tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	return &Context{Tape: tape, variables: make(map[*Parameter]*autograd.Variable)}, nil
}

// NewContextWithBorrowedLeaves membuat Context inferensi yang leaf
// parameternya menahan handle storage alih-alih menyalin setiap
// parameter per Variable. Semantik salinan NewVariable dipertahankan
// untuk pelatihan (parameter berubah antar langkah oleh optimizer);
// mode ini hanya benar bila parameter tidak dimutasi selama forward
// (inferensi/generasi). Tanpa mode ini, forward inferensi per langkah
// menyalin seluruh parameter (termasuk embedding) setiap kali.
func NewContextWithBorrowedLeaves(tape *autograd.Tape) (*Context, error) {
	ctx, err := NewContext(tape)
	if err != nil {
		return nil, err
	}
	ctx.borrowLeaves = true
	return ctx, nil
}

// NewContextWithBudget membuat Context dengan budget memori: output op
// nn (termasuk attention) dan alokasi langsung lewat Context.NewTensor
// dicadangkan dari budget kategori activations dan dilepas saat tensor
// hasilnya ditutup. Budget nil berperilaku seperti NewContext.
func NewContextWithBudget(tape *autograd.Tape, budget *memory.Budget) (*Context, error) {
	ctx, err := NewContext(tape)
	if err != nil {
		return nil, err
	}
	if err := ctx.SetBudget(budget); err != nil {
		return nil, err
	}
	return ctx, nil
}

// SetBudget memasang budget aktivasi pada context. Pemanggilan dengan
// nil melepas pemasangan. Reservasi yang sudah terpasang pada tensor
// yang hidup tetap berlaku sampai tensor itu ditutup.
func (c *Context) SetBudget(budget *memory.Budget) error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	if budget != nil && budget.Stats().Policy == memory.PressureQueue {
		// Alokasi aktivasi lewat tensor tidak membawa context pemanggil
		// yang bisa menunggu antrean; tolak seperti KV cache.
		return fmt.Errorf("%w: activation budget requires reject, evict, or bounded policy", errs.ErrInvalidArgument)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	var allocator storage.Allocator
	if budget != nil {
		created, err := memory.NewBudgetAllocator(budget, memory.MemoryActivations, nil)
		if err != nil {
			return err
		}
		allocator = created
	}
	c.budget = budget
	c.allocator = allocator
	if c.Tape != nil {
		c.Tape.SetAllocator(c.allocator)
	}
	return nil
}

// Budget mengembalikan budget terpasang, atau nil.
func (c *Context) Budget() *memory.Budget {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.budget
}

// Allocator mengembalikan allocator aktivasi context, atau nil bila
// tidak ada budget terpasang.
func (c *Context) Allocator() storage.Allocator {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.allocator
}

// BackwardContext mengembalikan context standar yang membawa allocator
// aktivasi context, untuk diteruskan ke Tape.Backward agar tensor grad
// hasil backward op nn juga dicadangkan dari budget yang sama.
func (c *Context) BackwardContext(ctx context.Context) context.Context {
	if allocator := c.Allocator(); allocator != nil {
		return tensor.WithAllocator(ctx, allocator)
	}
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

// NewTensor mengalokasikan tensor aktivasi lewat allocator context bila
// budget terpasang, selain itu heap default.
func (c *Context) NewTensor(elementType dtype.DType, dimensions ...int64) (*tensor.Tensor, error) {
	if allocator := c.Allocator(); allocator != nil {
		return tensor.NewTensorWithAllocator(allocator, elementType, dimensions...)
	}
	return tensor.NewTensor(elementType, dimensions...)
}

// Variable mengembalikan variabel autograd untuk parameter dan membuatnya sekali
// per Context. Parameter dengan requiresGrad=false tetap dibuat sebagai leaf.
func (c *Context) Variable(parameter *Parameter) (*autograd.Variable, error) {
	if c == nil || c.Tape == nil || parameter == nil {
		return nil, errs.ErrInvalidArgument
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if variable := c.variables[parameter]; variable != nil {
		return variable, nil
	}
	value := parameter.Value()
	if value == nil {
		return nil, errs.ErrInvalidState
	}
	var variable *autograd.Variable
	var err error
	if c.borrowLeaves {
		variable, err = c.Tape.NewVariableBorrowed(value, parameter.RequiresGrad())
	} else {
		variable, err = c.Tape.NewVariable(value, parameter.RequiresGrad())
	}
	if err != nil {
		return nil, err
	}
	c.variables[parameter] = variable
	return variable, nil
}

// Gradient mengembalikan salinan gradien parameter pada Context ini.
func (c *Context) Gradient(parameter *Parameter) (*tensor.Tensor, error) {
	variable, err := c.Variable(parameter)
	if err != nil {
		return nil, err
	}
	return variable.Grad()
}

// HasGradient melaporkan apakah gradien parameter sudah tersedia.
func (c *Context) HasGradient(parameter *Parameter) bool {
	gradient, err := c.Gradient(parameter)
	if err != nil {
		return false
	}
	return gradient.Close() == nil
}

// Parameters mengembalikan parameter yang sudah terikat pada Context.
func (c *Context) Parameters() []*Parameter {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	result := make([]*Parameter, 0, len(c.variables))
	for parameter := range c.variables {
		result = append(result, parameter)
	}
	return result
}
