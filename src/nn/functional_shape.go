package nn

import (
	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
)

func contextTape(ctx *Context) (*autograd.Tape, error) {
	if ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	return ctx.Tape, nil
}

// Concat menggabungkan beberapa variabel pada satu axis. Gradient dipotong
// kembali ke shape masing-masing input oleh rule built-in tape.
func Concat(ctx *Context, inputs []*autograd.Variable, axis int) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Concat(inputs, axis)
}

// Stack menumpuk variabel ber-shape sama pada axis baru.
func Stack(ctx *Context, inputs []*autograd.Variable, axis int) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Stack(inputs, axis)
}

// Split memecah variabel menjadi beberapa bagian pada satu axis.
func Split(ctx *Context, input *autograd.Variable, axis int, sizes []int64) ([]*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Split(input, axis, sizes)
}

// Where memilih elemen x ketika cond tidak nol dan y ketika cond nol.
func Where(ctx *Context, cond, x, y *autograd.Variable) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Where(cond, x, y)
}

// Gather mengambil elemen data menurut index sepanjang axis.
func Gather(ctx *Context, data, index *autograd.Variable, axis int) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Gather(data, index, axis)
}

// Scatter menulis src ke posisi index pada salinan data (last write wins).
func Scatter(ctx *Context, data, index, src *autograd.Variable, axis int) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Scatter(data, index, src, axis)
}

// Solve menyelesaikan A X = B untuk A persegi dan B rank-1/rank-2.
func Solve(ctx *Context, a, b *autograd.Variable) (*autograd.Variable, error) {
	tape, err := contextTape(ctx)
	if err != nil {
		return nil, err
	}
	return tape.Solve(a, b)
}
