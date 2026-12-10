// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"
	"math"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// AccumulationDtype mengidentifikasi dtype yang digunakan untuk akumulasi
// selama komputasi mixed-precision. Akumulasi di float32 mencegah underflow
// dan overflow saat parameter/aktivasi disimpan di float16/bfloat16/int8.
type AccumulationDtype uint8

const (
	// AccumulateFloat32 akumulasi dalam float32 (default, paling stabil).
	AccumulateFloat32 AccumulationDtype = iota
	// AccumulateFloat64 akumulasi dalam float64 (maksimum presisi).
	AccumulateFloat64
)

// String mengembalikan nama kanonik tipe akumulasi.
func (a AccumulationDtype) String() string {
	switch a {
	case AccumulateFloat32:
		return "float32"
	case AccumulateFloat64:
		return "float64"
	default:
		return fmt.Sprintf("accum(%d)", a)
	}
}

// Valid melaporkan apakah a adalah tipe akumulasi yang terdefinisi.
func (a AccumulationDtype) Valid() bool {
	switch a {
	case AccumulateFloat32, AccumulateFloat64:
		return true
	}
	return false
}

// MixedPrecisionPolicy menggabungkan kebijakan presisi parameter/komputasi
// (dari PrecisionPolicy di paket training) dengan skema kuantisasi dan
// tipe akumulasi untuk eksekusi mixed-precision lengkap.
type MixedPrecisionPolicy struct {
	// ParamDtype adalah dtype untuk penyimpanan parameter model.
	ParamDtype dtype.DType
	// ComputeDtype adalah dtype untuk komputasi forward/backward.
	ComputeDtype dtype.DType
	// QuantScheme adalah skema kuantisasi untuk bobot yang disimpan.
	QuantScheme Scheme
	// QuantParams adalah parameter kuantisasi (skala/titik-nol) untuk bobot.
	QuantParams *QuantParams
	// AccumDtype adalah dtype untuk akumulasi komputasi.
	AccumDtype AccumulationDtype
	// LossScale adalah skalar loss untuk mencegah underflow gradien.
	LossScale float64
	// ClampGradients membatasi gradien ke rentang yang aman setelah dequantisasi.
	ClampGradients bool
}

// DefaultMixedPrecisionPolicy mengembalikan kebijakan default: semua float32,
// tidak ada kuantisasi, akumulasi float32, tanpa scaling.
func DefaultMixedPrecisionPolicy() MixedPrecisionPolicy {
	return MixedPrecisionPolicy{
		ParamDtype:     dtype.Float32,
		ComputeDtype:   dtype.Float32,
		QuantScheme:    SchemeNone,
		QuantParams:    nil,
		AccumDtype:     AccumulateFloat32,
		LossScale:      1.0,
		ClampGradients: false,
	}
}

// Validate memastikan kebijakan valid dan konsisten.
func (p MixedPrecisionPolicy) Validate() error {
	for _, d := range []dtype.DType{p.ParamDtype, p.ComputeDtype} {
		switch d {
		case dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64:
			// valid
		default:
			return fmt.Errorf("%w: unsupported precision dtype %s", errs.ErrUnsupportedDType, d)
		}
	}
	if !p.AccumDtype.Valid() {
		return fmt.Errorf("%w: invalid accumulation dtype %q", errs.ErrInvalidArgument, p.AccumDtype)
	}
	if !(p.LossScale > 0) || math.IsInf(p.LossScale, 1) {
		return fmt.Errorf("%w: loss scale must be positive and finite, got %g", errs.ErrInvalidArgument, p.LossScale)
	}
	if p.QuantScheme != SchemeNone && p.QuantParams == nil {
		return fmt.Errorf("%w: quant scheme %q requires QuantParams", errs.ErrInvalidArgument, p.QuantScheme)
	}
	if p.QuantParams != nil {
		if err := p.QuantParams.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// MixedPrecisionExecutor mengeksekusi komputasi mixed-pression: parameter
// disimpan di ParamDtype (mungkin terkuantisasi), komputasi dilakukan di
// ComputeDtype, dan akumulasi dilakukan di AccumDtype untuk stabilitas
// numerik.
type MixedPrecisionExecutor struct {
	mu     sync.Mutex
	policy MixedPrecisionPolicy
	// paramStorage menyimpan salinan parameter dalam bentuk terkuantisasi
	// atau low-precision untuk setiap nama parameter.
	paramStorage map[string]*tensor.Tensor
	// floatParams menyimpan saluran float32 master untuk setiap parameter
	// (sumber kebenaran saat ParameterDtype low precision).
	floatParams map[string][]float32
}

// NewMixedPrecisionExecutor membuat executor baru dengan kebijakan yang
// diberikan.
func NewMixedPrecisionExecutor(policy MixedPrecisionPolicy) (*MixedPrecisionExecutor, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	return &MixedPrecisionExecutor{
		policy:       policy,
		paramStorage: make(map[string]*tensor.Tensor),
		floatParams:  make(map[string][]float32),
	}, nil
}

// RegisterParameter mendaftarkan parameter dengan nama dan nilai float32
// awal. Parameter disimpan sesuai ParamDtype kebijakan; salinan float32 master
// disimpan untuk akumulasi.
func (e *MixedPrecisionExecutor) RegisterParameter(name string, values []float32) error {
	if e == nil {
		return errs.ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if name == "" {
		return errs.ErrInvalidArgument
	}
	if _, exists := e.paramStorage[name]; exists {
		return fmt.Errorf("%w: parameter %q already registered", errs.ErrInvalidArgument, name)
	}
	// Tulis storage dulu; daftarkan master hanya setelah storage
	// berhasil dibuat, agar kegagalan tidak menyisakan entri setengah
	// terdaftar (master tanpa storage).
	stored, err := tensor.NewTensor(e.policy.ParamDtype, int64(len(values)))
	if err != nil {
		return err
	}
	if err := writeParamValues(stored, values); err != nil {
		stored.Close()
		return err
	}
	e.floatParams[name] = append([]float32(nil), values...)
	e.paramStorage[name] = stored
	return nil
}

// GetParameter mengembalikan nilai parameter dalam bentuk float32 (dari
// floatParams master), tidak dari penyimpanan terkuantisasi.
func (e *MixedPrecisionExecutor) GetParameter(name string) ([]float32, error) {
	if e == nil {
		return nil, errs.ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	values, ok := e.floatParams[name]
	if !ok {
		return nil, fmt.Errorf("%w: parameter %q not registered", errs.ErrInvalidArgument, name)
	}
	result := make([]float32, len(values))
	copy(result, values)
	return result, nil
}

// SetParameter memperbarui nilai parameter (dalam float32) dan menyimpan
// kembali sesuai ParamDtype.
func (e *MixedPrecisionExecutor) SetParameter(name string, values []float32) error {
	if e == nil {
		return errs.ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if _, ok := e.floatParams[name]; !ok {
		return fmt.Errorf("%w: parameter %q not registered", errs.ErrInvalidArgument, name)
	}
	if len(values) != len(e.floatParams[name]) {
		return fmt.Errorf("%w: parameter %q length mismatch: got %d, want %d", errs.ErrInvalidArgument, name, len(values), len(e.floatParams[name]))
	}
	// Tulis storage dulu; mutasi master float32 hanya setelah tulis
	// berhasil, agar kegagalan tulis tidak meninggalkan master dan
	// storage tidak sinkron.
	stored := e.paramStorage[name]
	if err := writeParamValues(stored, values); err != nil {
		return err
	}
	copy(e.floatParams[name], values)
	return nil
}

// writeParamValues menulis nilai float32 ke tensor sesuai dtype target,
// dengan konversi eksplisit untuk Float16 dan BFloat16.
func writeParamValues(stored *tensor.Tensor, values []float32) error {
	if stored == nil {
		return errs.ErrInvalidArgument
	}
	meta, err := stored.Metadata()
	if err != nil {
		return err
	}
	switch meta.DType() {
	case dtype.Float32:
		if err := tensor.Write(stored, values); err != nil {
			return err
		}
	case dtype.Float64:
		f64 := make([]float64, len(values))
		for i, v := range values {
			f64[i] = float64(v)
		}
		if err := tensor.Write(stored, f64); err != nil {
			return err
		}
	case dtype.Float16:
		bits := make([]tensor.Float16Bits, len(values))
		for i, v := range values {
			bits[i] = Float32ToFloat16(v)
		}
		if err := tensor.Write(stored, bits); err != nil {
			return err
		}
	case dtype.BFloat16:
		bits := make([]tensor.BFloat16Bits, len(values))
		for i, v := range values {
			bits[i] = Float32ToBFloat16(v)
		}
		if err := tensor.Write(stored, bits); err != nil {
			return err
		}
	default:
		return fmt.Errorf("%w: unsupported param dtype %s", errs.ErrUnsupportedDType, meta.DType())
	}
	return nil
}

// Accumulate menambahkan gradien (dalam float32) ke parameter master dengan
// akumulasi di AccumDtype, lalu menerapkan LossScale dan optional clipping.
func (e *MixedPrecisionExecutor) Accumulate(name string, gradient []float32, lr float64) error {
	if e == nil {
		return errs.ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	values, ok := e.floatParams[name]
	if !ok {
		return fmt.Errorf("%w: parameter %q not registered", errs.ErrInvalidArgument, name)
	}
	if len(gradient) != len(values) {
		return fmt.Errorf("%w: gradient length mismatch for %q: got %d, want %d", errs.ErrInvalidArgument, name, len(gradient), len(values))
	}

	scale := float64(e.policy.LossScale)
	// Hitung ke salinan kerja; commit ke master hanya setelah penulisan
	// storage berhasil, agar kegagalan tulis tidak memutasi separuh
	// parameter yang sudah terakumulasi.
	updated := make([]float32, len(values))
	copy(updated, values)
	for i := range updated {
		g := float64(gradient[i]) / scale
		updated[i] -= float32(lr * g)
		if e.policy.ClampGradients {
			if updated[i] > 1e4 {
				updated[i] = 1e4
			}
			if updated[i] < -1e4 {
				updated[i] = -1e4
			}
		}
	}

	// Simpan kembali sesuai ParamDtype, lalu commit salinan kerja.
	stored := e.paramStorage[name]
	if err := writeParamValues(stored, updated); err != nil {
		return err
	}
	copy(values, updated)
	return nil
}

// ApplyQuantization menerapkan skema kuantisasi QuantScheme pada parameter
// yang terdaftar dan menyimpan hasilnya di paramStorage. Digunakan sebelum
// menyimpan checkpoint atau mengekspor model.
func (e *MixedPrecisionExecutor) ApplyQuantization() error {
	if e == nil {
		return errs.ErrInvalidArgument
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.policy.QuantScheme == SchemeNone || e.policy.QuantParams == nil {
		return nil
	}
	// Fase 1: hitung nilai terkuantisasi untuk SEMUA parameter tanpa
	// memutasi state apa pun. Fase 2: tulis dan commit. Kegagalan pada
	// fase 1 (mis. parameter kedua tidak cocok dengan skema) tidak
	// boleh menyisakan parameter pertama yang sudah terkuantisasi.
	computed := make(map[string][]float32, len(e.floatParams))
	for name, values := range e.floatParams {
		// Buat tensor float32 dari nilai master.
		floatTensor, err := tensor.NewTensor(dtype.Float32, int64(len(values)))
		if err != nil {
			return err
		}
		if err := tensor.Write(floatTensor, values); err != nil {
			floatTensor.Close()
			return err
		}
		// Kuantisasi ke int8 (atau skema lain di masa depan) lalu dequantisasi
		// untuk menyimpan representasi yang terkuantisasi dalam float32.
		quantized, err := QuantizeInt8(floatTensor, *e.policy.QuantParams)
		if err != nil {
			floatTensor.Close()
			return err
		}
		dequantized, err := DequantizeInt8(quantized, *e.policy.QuantParams)
		quantized.Close()
		if err != nil {
			floatTensor.Close()
			return err
		}
		qvalues, err := tensor.Read[float32](dequantized)
		dequantized.Close()
		floatTensor.Close()
		if err != nil {
			return err
		}
		computed[name] = qvalues
	}
	// Fase 2: tulis ke storage (dengan konversi dtype eksplisit, bukan
	// tensor.Write float32 mentah yang gagal pada ParamDtype
	// float16/bfloat16) lalu commit ke master.
	for name, values := range e.floatParams {
		qvalues := computed[name]
		stored := e.paramStorage[name]
		if err := writeParamValues(stored, qvalues); err != nil {
			return err
		}
		copy(values, qvalues)
	}
	return nil
}

// Stats mengembalikan statistik executor untuk diagnostik.
func (e *MixedPrecisionExecutor) Stats() map[string]interface{} {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	result := make(map[string]interface{}, len(e.floatParams))
	for name, values := range e.floatParams {
		var minVal, maxVal, sum float64
		for i, v := range values {
			fv := float64(v)
			if i == 0 {
				minVal = fv
				maxVal = fv
			}
			if fv < minVal {
				minVal = fv
			}
			if fv > maxVal {
				maxVal = fv
			}
			sum += fv
		}
		result[name] = map[string]interface{}{
			"count":        len(values),
			"min":          minVal,
			"max":          maxVal,
			"mean":         sum / float64(len(values)),
			"paramDtype":   e.policy.ParamDtype.String(),
			"computeDtype": e.policy.ComputeDtype.String(),
		}
	}
	return result
}

// Close melepaskan semua resource executor.
func (e *MixedPrecisionExecutor) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, stored := range e.paramStorage {
		_ = stored.Close()
	}
	e.paramStorage = make(map[string]*tensor.Tensor)
	e.floatParams = make(map[string][]float32)
	return nil
}
