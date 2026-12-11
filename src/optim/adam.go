package optim

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// AdamConfig mengonfigurasi Adam/AdamW. AdamW memakai weight decay terpisah.
type AdamConfig struct {
	LearningRate float64
	Beta1        float64
	Beta2        float64
	Epsilon      float64
	WeightDecay  float64
	AdamW        bool
}

// Adam mengimplementasikan Adam dan AdamW dengan state per parameter.
type Adam struct {
	mu      sync.Mutex
	rate    float64
	beta1   float64
	beta2   float64
	epsilon float64
	decay   float64
	adamW   bool
	steps   map[string]int64
	moments optimizerState
	closed  bool
}

// NewAdam membuat optimizer Adam atau AdamW.
func NewAdam(config AdamConfig) (*Adam, error) {
	if err := validateLearningRate(config.LearningRate); err != nil {
		return nil, err
	}
	beta1, beta2 := config.Beta1, config.Beta2
	if beta1 == 0 {
		beta1 = 0.9
	}
	if beta2 == 0 {
		beta2 = 0.999
	}
	epsilon := config.Epsilon
	if epsilon == 0 {
		epsilon = 1e-8
	}
	if beta1 <= 0 || beta1 >= 1 || beta2 <= 0 || beta2 >= 1 || epsilon <= 0 || config.WeightDecay < 0 ||
		math.IsNaN(beta1) || math.IsNaN(beta2) || math.IsNaN(epsilon) || math.IsNaN(config.WeightDecay) ||
		math.IsInf(beta1, 0) || math.IsInf(beta2, 0) || math.IsInf(epsilon, 0) || math.IsInf(config.WeightDecay, 0) {
		return nil, fmt.Errorf("%w: invalid Adam configuration", errs.ErrInvalidArgument)
	}
	return &Adam{
		rate:    config.LearningRate,
		beta1:   beta1,
		beta2:   beta2,
		epsilon: epsilon,
		decay:   config.WeightDecay,
		adamW:   config.AdamW,
		steps:   make(map[string]int64),
		moments: make(optimizerState),
	}, nil
}

// AdamStateSnapshot adalah potret momen Adam yang belum dikoreksi bias.
// Langkah di sini adalah jumlah langkah yang sudah selesai sebelum langkah
// berikutnya; koreksi bias berikutnya memakai langkah+1.
type AdamStateSnapshot struct {
	Steps         map[string]int64
	FirstMoments  map[string][]float64
	SecondMoments map[string][]float64
}

// NewAdamWithState membuat Adam/AdamW dengan momen dan langkah yang sudah
// dipulihkan. Peta dan setiap slice disalin. Ketiga peta harus memiliki kunci
// yang sama; langkah negatif, panjang momen yang tidak sama, nama kosong,
// dan nilai non-finite ditolak.
func NewAdamWithState(config AdamConfig, snapshot AdamStateSnapshot) (*Adam, error) {
	optimizer, err := NewAdam(config)
	if err != nil {
		return nil, err
	}
	if len(snapshot.Steps) != len(snapshot.FirstMoments) || len(snapshot.Steps) != len(snapshot.SecondMoments) {
		return nil, fmt.Errorf("%w: Adam state maps must cover the same parameters", errs.ErrInvalidArgument)
	}
	steps := make(map[string]int64, len(snapshot.Steps))
	moments := make(optimizerState, len(snapshot.Steps))
	for name, step := range snapshot.Steps {
		if name == "" {
			return nil, fmt.Errorf("%w: optimizer state parameter name is required", errs.ErrInvalidArgument)
		}
		if step < 0 {
			return nil, fmt.Errorf("%w: Adam step for %q must be non-negative", errs.ErrInvalidArgument, name)
		}
		first, hasFirst := snapshot.FirstMoments[name]
		second, hasSecond := snapshot.SecondMoments[name]
		if !hasFirst || !hasSecond {
			return nil, fmt.Errorf("%w: Adam state for %q is incomplete", errs.ErrInvalidArgument, name)
		}
		if len(first) != len(second) {
			return nil, fmt.Errorf("%w: Adam moments for %q have different lengths", errs.ErrInvalidArgument, name)
		}
		if err := validateFiniteVector(name, first); err != nil {
			return nil, err
		}
		if err := validateFiniteVector(name, second); err != nil {
			return nil, err
		}
		steps[name] = step
		moments[name] = stateEntry{vectors: [][]float64{
			append([]float64(nil), first...),
			append([]float64(nil), second...),
		}}
	}
	optimizer.steps = steps
	optimizer.moments = moments
	return optimizer, nil
}

// Name mengembalikan identifier optimizer.
func (o *Adam) Name() string {
	if o.adamW {
		return "adamw"
	}
	return "adam"
}

// LearningRate mengembalikan learning rate saat ini.
func (o *Adam) LearningRate() float64 {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.rate
}

// SetLearningRate mengubah learning rate untuk langkah berikutnya.
func (o *Adam) SetLearningRate(rate float64) error {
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
// Step bersifat atomik terhadap kegagalan yang terdeteksi: semua
// validasi dan komputasi dilakukan pada salinan state lebih dulu
// (fase prepare); fase commit menyimpan state hanya setelah Update
// parameter berhasil, dan kegagalan commit memulihkan parameter dan
// state yang sudah ter-commit pada panggilan ini (rollback).
func (o *Adam) Step(ctx *nn.Context, parameters []Param) error {
	ordered, err := validateParameters(parameters)
	if err != nil {
		return err
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.closed {
		return errs.ErrInvalidState
	}
	type preparedAdam struct {
		item        Param
		hasGradient bool
		newEntry    stateEntry
		oldEntry    stateEntry
		hadEntry    bool
		// freshWork menandai momen lama yang dibuang karena
		// panjangnya tidak cocok dengan parameter (bug-hunt B7):
		// jumlah langkah ikut direset agar koreksi bias memakai
		// momen segar, bukan step lama.
		freshWork bool
		newStep   int64
		oldStep   int64
		hadStep   bool
		applied   []float64
		current   []float64
	}
	prepared := make([]preparedAdam, 0, len(ordered))
	for _, item := range ordered {
		count, err := paramCount(item.Parameter)
		if err != nil {
			return err
		}
		gradient, hasGradient, err := gradientValues(ctx, item.Parameter)
		if err != nil {
			return err
		}
		entry, hadEntry := o.moments[item.Name]
		work := cloneStateEntry(entry)
		freshWork := false
		if len(work.vectors) != 2 || len(work.vectors[0]) != count || len(work.vectors[1]) != count {
			work = stateEntry{vectors: zeroVectors(count, count)}
			freshWork = true
		}
		p := preparedAdam{
			item: item, hasGradient: hasGradient, newEntry: work,
			oldEntry: cloneStateEntry(entry), hadEntry: hadEntry, freshWork: freshWork,
			oldStep: o.steps[item.Name],
		}
		_, p.hadStep = o.steps[item.Name]
		if !hasGradient {
			prepared = append(prepared, p)
			continue
		}
		if len(gradient) != count {
			return fmt.Errorf("%w: gradient for %q has %d values, want %d", errs.ErrGradientShapeMismatch, item.Name, len(gradient), count)
		}
		step := o.steps[item.Name] + 1
		if p.freshWork {
			step = 1
		}
		biasCorrection1 := 1 - math.Pow(o.beta1, float64(step))
		biasCorrection2 := 1 - math.Pow(o.beta2, float64(step))
		if biasCorrection1 == 0 || biasCorrection2 == 0 {
			return fmt.Errorf("%w: Adam bias correction underflow for %q", errs.ErrInvalidState, item.Name)
		}
		current, err := readFloatValues(item.Parameter.Value())
		if err != nil {
			return err
		}
		applied := make([]float64, count)
		for index := 0; index < count; index++ {
			value := gradient[index]
			if o.decay != 0 && !o.adamW {
				value += o.decay * current[index]
			}
			work.vectors[0][index] = o.beta1*work.vectors[0][index] + (1-o.beta1)*value
			work.vectors[1][index] = o.beta2*work.vectors[1][index] + (1-o.beta2)*value*value
			correctedFirst := work.vectors[0][index] / biasCorrection1
			correctedSecond := work.vectors[1][index] / biasCorrection2
			applied[index] = correctedFirst / (math.Sqrt(correctedSecond) + o.epsilon)
			if o.adamW && o.decay != 0 {
				applied[index] += o.decay * current[index]
			}
		}
		p.newEntry = work
		p.newStep = step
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
				if p.hadStep {
					o.steps[p.item.Name] = p.oldStep
				} else {
					delete(o.steps, p.item.Name)
				}
			}
			if p.hadEntry {
				o.moments[p.item.Name] = p.oldEntry
			} else {
				delete(o.moments, p.item.Name)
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
			o.steps[p.item.Name] = p.newStep
		} else if p.freshWork {
			o.steps[p.item.Name] = 0
		}
		o.moments[p.item.Name] = p.newEntry
	}
	return nil
}

// MarshalState menyandikan langkah dan momen pertama/kedua setiap parameter.
func (o *Adam) MarshalState(parameters []Param) ([]byte, error) {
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
		entry := o.moments[item.Name]
		stepScalar := float64(o.steps[item.Name])
		if len(entry.vectors) != 2 || len(entry.vectors[0]) != count || len(entry.vectors[1]) != count {
			// Momen dibuang ke nol; langkah ikut ditulis 0 agar
			// pasangan yang tersimpan konsisten sebagai state
			// segar (bug-hunt B7).
			entry = stateEntry{vectors: zeroVectors(count, count)}
			stepScalar = 0
		}
		entries[item.Name] = stateEntry{
			scalars: []float64{stepScalar},
			vectors: [][]float64{
				append([]float64(nil), entry.vectors[0]...),
				append([]float64(nil), entry.vectors[1]...),
			},
		}
	}
	return encodeState(entries)
}

// UnmarshalState memulihkan momen dan menolak state yang tidak cocok.
func (o *Adam) UnmarshalState(parameters []Param, data []byte) error {
	ordered, err := validateParameters(parameters)
	if err != nil {
		return err
	}
	decoded, err := decodeState(data)
	if err != nil {
		return err
	}
	restored := make(optimizerState, len(ordered))
	steps := make(map[string]int64, len(ordered))
	for _, item := range ordered {
		count, err := paramCount(item.Parameter)
		if err != nil {
			return err
		}
		entry, exists := decoded[item.Name]
		if !exists {
			return fmt.Errorf("%w: missing optimizer state %q", errs.ErrInvalidArgument, item.Name)
		}
		if err := validateStateEntry(item.Name, entry, 1, count, count); err != nil {
			return err
		}
		step := entry.scalars[0]
		// float64(math.MaxInt64) pembulatannya menjadi 2^63, jadi batas atas
		// harus eksklusif agar tidak dikonversi menjadi MinInt64.
		if step < 0 || step >= float64(math.MaxInt64) || math.Trunc(step) != step {
			return fmt.Errorf("%w: invalid optimizer step for %q", errs.ErrInvalidState, item.Name)
		}
		steps[item.Name] = int64(step)
		restored[item.Name] = stateEntry{vectors: [][]float64{
			append([]float64(nil), entry.vectors[0]...),
			append([]float64(nil), entry.vectors[1]...),
		}}
	}
	if len(decoded) != len(ordered) {
		return fmt.Errorf("%w: optimizer state contains unknown parameters", errs.ErrInvalidArgument)
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.closed {
		return errs.ErrInvalidState
	}
	o.steps = steps
	o.moments = restored
	return nil
}

// Close membersihkan state dan membuat optimizer tidak bisa dipakai lagi.
func (o *Adam) Close() error {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.steps = nil
	o.moments = nil
	o.closed = true
	return nil
}
