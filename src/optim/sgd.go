package optim

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// SGDConfig mengonfigurasi SGD. Weight decay bersifat coupled L2.
type SGDConfig struct {
	LearningRate float64
	Momentum     float64
	WeightDecay  float64
	Nesterov     bool
}

// SGD adalah stochastic gradient descent dengan momentum opsional.
type SGD struct {
	mu         sync.Mutex
	rate       float64
	momentum   float64
	decay      float64
	nesterov   bool
	velocities map[string][]float64
	closed     bool
}

// NewSGD membuat optimizer SGD dan memvalidasi konfigurasinya.
func NewSGD(config SGDConfig) (*SGD, error) {
	if err := validateLearningRate(config.LearningRate); err != nil {
		return nil, err
	}
	if config.Momentum < 0 || config.Momentum >= 1 || config.WeightDecay < 0 ||
		math.IsNaN(config.Momentum) || math.IsInf(config.Momentum, 0) ||
		math.IsNaN(config.WeightDecay) || math.IsInf(config.WeightDecay, 0) {
		return nil, fmt.Errorf("%w: invalid SGD momentum or weight decay", errs.ErrInvalidArgument)
	}
	return &SGD{
		rate:       config.LearningRate,
		momentum:   config.Momentum,
		decay:      config.WeightDecay,
		nesterov:   config.Nesterov,
		velocities: make(map[string][]float64),
	}, nil
}

// NewSGDWithState membuat SGD dengan velocity yang sudah dipulihkan.
// Peta dan setiap slice disalin; nama kosong dan nilai non-finite ditolak.
// Panjang velocity terhadap parameter target divalidasi saat state dipakai
// atau diserialisasi dengan parameter terkait.
func NewSGDWithState(config SGDConfig, velocities map[string][]float64) (*SGD, error) {
	optimizer, err := NewSGD(config)
	if err != nil {
		return nil, err
	}
	copied := make(map[string][]float64, len(velocities))
	for name, velocity := range velocities {
		if name == "" {
			return nil, fmt.Errorf("%w: optimizer state parameter name is required", errs.ErrInvalidArgument)
		}
		if err := validateFiniteVector(name, velocity); err != nil {
			return nil, err
		}
		copied[name] = append([]float64(nil), velocity...)
	}
	optimizer.velocities = copied
	return optimizer, nil
}

// Name mengembalikan identifier optimizer.
func (o *SGD) Name() string { return "sgd" }

// LearningRate mengembalikan learning rate saat ini.
func (o *SGD) LearningRate() float64 {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.rate
}

// SetLearningRate mengubah learning rate untuk langkah berikutnya.
func (o *SGD) SetLearningRate(rate float64) error {
	if err := validateLearningRate(rate); err != nil {
		return err
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.closed {
		return errs.ErrInvalidState
	}
	o.rate = rate
	return nil
}

// Step memperbarui semua parameter yang memiliki gradien pada Context.
// Seperti Adam.Step, kegagalan tidak boleh meninggalkan commit parsial:
// komputasi dilakukan pada salinan velocity lebih dulu, state disimpan
// hanya setelah Update berhasil, dan kegagalan commit memulihkan
// parameter serta velocity yang sudah ter-commit pada panggilan ini.
func (o *SGD) Step(ctx *nn.Context, parameters []Param) error {
	ordered, err := validateParameters(parameters)
	if err != nil {
		return err
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.closed {
		return errs.ErrInvalidState
	}
	type preparedSGD struct {
		item        Param
		hasGradient bool
		newVelocity []float64
		oldVelocity []float64
		hadVelocity bool
		applied     []float64
		current     []float64
	}
	prepared := make([]preparedSGD, 0, len(ordered))
	for _, item := range ordered {
		count, err := paramCount(item.Parameter)
		if err != nil {
			return err
		}
		gradient, hasGradient, err := gradientValues(ctx, item.Parameter)
		if err != nil {
			return err
		}
		oldVelocity, hadVelocity := o.velocities[item.Name]
		velocity := append([]float64(nil), oldVelocity...)
		if len(velocity) != count {
			velocity = make([]float64, count)
		}
		p := preparedSGD{
			item: item, hasGradient: hasGradient, newVelocity: velocity,
			oldVelocity: append([]float64(nil), oldVelocity...), hadVelocity: hadVelocity,
		}
		if !hasGradient {
			prepared = append(prepared, p)
			continue
		}
		if len(gradient) != count {
			return fmt.Errorf("%w: gradient for %q has %d values, want %d", errs.ErrGradientShapeMismatch, item.Name, len(gradient), count)
		}
		current, err := readFloatValues(item.Parameter.Value())
		if err != nil {
			return err
		}
		applied := make([]float64, count)
		for index := 0; index < count; index++ {
			value := gradient[index]
			if o.decay != 0 {
				value += o.decay * current[index]
			}
			if o.momentum == 0 {
				applied[index] = value
				continue
			}
			velocity[index] = o.momentum*velocity[index] + value
			applied[index] = velocity[index]
			if o.nesterov {
				applied[index] += o.momentum * velocity[index]
			}
		}
		p.applied = applied
		p.current = current
		prepared = append(prepared, p)
	}

	rollback := func(upto int, cause error) error {
		joined := cause
		for j := upto; j >= 0; j-- {
			p := &prepared[j]
			if p.hasGradient {
				snapshot := p.current
				if err := p.item.Parameter.Update(func(values []float64) ([]float64, error) {
					copy(values, snapshot)
					return values, nil
				}); err != nil {
					joined = errors.Join(joined, err)
				}
			}
			if p.hadVelocity {
				o.velocities[p.item.Name] = p.oldVelocity
			} else {
				delete(o.velocities, p.item.Name)
			}
		}
		return joined
	}
	for i := range prepared {
		p := &prepared[i]
		if p.hasGradient {
			if err := p.item.Parameter.Update(func(values []float64) ([]float64, error) {
				for index := range values {
					values[index] -= o.rate * p.applied[index]
				}
				return values, nil
			}); err != nil {
				return rollback(i, err)
			}
		}
		o.velocities[p.item.Name] = p.newVelocity
	}
	return nil
}

// MarshalState menyandikan velocity setiap parameter.
func (o *SGD) MarshalState(parameters []Param) ([]byte, error) {
	ordered, err := validateParameters(parameters)
	if err != nil {
		return nil, err
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	entries := make(optimizerState, len(ordered))
	for _, item := range ordered {
		count, err := paramCount(item.Parameter)
		if err != nil {
			return nil, err
		}
		velocity := append([]float64(nil), o.velocities[item.Name]...)
		if len(velocity) != count {
			velocity = make([]float64, count)
		}
		entries[item.Name] = stateEntry{vectors: [][]float64{velocity}}
	}
	return encodeState(entries)
}

// UnmarshalState memulihkan velocity dan menolak parameter yang tidak cocok.
func (o *SGD) UnmarshalState(parameters []Param, data []byte) error {
	ordered, err := validateParameters(parameters)
	if err != nil {
		return err
	}
	decoded, err := decodeState(data)
	if err != nil {
		return err
	}
	restored := make(map[string][]float64, len(ordered))
	for _, item := range ordered {
		count, err := paramCount(item.Parameter)
		if err != nil {
			return err
		}
		entry, exists := decoded[item.Name]
		if !exists {
			return fmt.Errorf("%w: missing optimizer state %q", errs.ErrInvalidArgument, item.Name)
		}
		if err := validateStateEntry(item.Name, entry, 0, count); err != nil {
			return err
		}
		restored[item.Name] = append([]float64(nil), entry.vectors[0]...)
	}
	if len(decoded) != len(ordered) {
		return fmt.Errorf("%w: optimizer state contains unknown parameters", errs.ErrInvalidArgument)
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.closed {
		return errs.ErrInvalidState
	}
	o.velocities = restored
	return nil
}

// Close membersihkan state dan membuat optimizer tidak bisa dipakai lagi.
func (o *SGD) Close() error {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.velocities = nil
	o.closed = true
	return nil
}
