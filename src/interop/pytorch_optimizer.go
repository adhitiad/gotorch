package interop

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
)

// PyTorchTrainingContractVersion adalah versi kontrak representasi state
// pelatihan hasil sanitasi yang diterima converter interop.
const PyTorchTrainingContractVersion uint32 = 1

// PyTorchSGDState adalah representasi state SGD hasil ekstraksi converter
// terpercaya. Struct ini bukan parser pickle: nama parameter adalah nama
// kanonik GoTorch, velocity sudah diratakan menurut urutan logis tensor,
// dan satu struct mewakili satu kelompok parameter dengan hiperparameter
// yang sama.
type PyTorchSGDState struct {
	LearningRate float64              `json:"learning_rate"`
	Momentum     float64              `json:"momentum"`
	WeightDecay  float64              `json:"weight_decay"`
	Dampening    float64              `json:"dampening"`
	Nesterov     bool                 `json:"nesterov"`
	Maximize     bool                 `json:"maximize"`
	Velocities   map[string][]float64 `json:"velocities,omitempty"`
}

// Validate memeriksa hiperparameter subset SGD yang didukung.
func (s PyTorchSGDState) Validate() error {
	if err := validateFiniteFloat("SGD learning rate", s.LearningRate); err != nil {
		return err
	}
	if s.LearningRate <= 0 || s.LearningRate > 1e30 {
		return fmt.Errorf("%w: SGD learning rate %g is out of range", errs.ErrInvalidArgument, s.LearningRate)
	}
	if err := validateFiniteFloat("SGD momentum", s.Momentum); err != nil {
		return err
	}
	if err := validateFiniteFloat("SGD weight decay", s.WeightDecay); err != nil {
		return err
	}
	if err := validateFiniteFloat("SGD dampening", s.Dampening); err != nil {
		return err
	}
	if s.Momentum < 0 || s.Momentum >= 1 {
		return fmt.Errorf("%w: SGD momentum %g is outside [0,1)", errs.ErrInvalidArgument, s.Momentum)
	}
	if s.WeightDecay < 0 {
		return fmt.Errorf("%w: SGD weight decay %g must be non-negative", errs.ErrInvalidArgument, s.WeightDecay)
	}
	if s.Dampening != 0 {
		return fmt.Errorf("%w: SGD dampening %g is unsupported; only dampening 0 can be converted", errs.ErrUnsupportedOperation, s.Dampening)
	}
	if s.Nesterov {
		return fmt.Errorf("%w: PyTorch Nesterov SGD is unsupported because its lookahead formula differs from GoTorch SGD", errs.ErrUnsupportedOperation)
	}
	if s.Maximize {
		return fmt.Errorf("%w: SGD maximize=true is unsupported", errs.ErrUnsupportedOperation)
	}
	return nil
}

// PyTorchAdamState adalah representasi state Adam/AdamW hasil ekstraksi
// converter terpercaya. Steps adalah jumlah langkah selesai per parameter,
// sedangkan ExpAvg dan ExpAvgSq adalah momen mentah sebelum koreksi bias.
// Vektor diratakan menurut urutan logis tensor parameter.
type PyTorchAdamState struct {
	AdamW        bool                 `json:"adamw"`
	LearningRate float64              `json:"learning_rate"`
	Beta1        float64              `json:"beta1"`
	Beta2        float64              `json:"beta2"`
	Epsilon      float64              `json:"epsilon"`
	WeightDecay  float64              `json:"weight_decay"`
	AMSGrad      bool                 `json:"amsgrad"`
	Maximize     bool                 `json:"maximize"`
	Steps        map[string]int64     `json:"steps"`
	ExpAvg       map[string][]float64 `json:"exp_avg"`
	ExpAvgSq     map[string][]float64 `json:"exp_avg_sq"`
}

// Validate memeriksa hiperparameter subset Adam/AdamW yang didukung.
func (s PyTorchAdamState) Validate() error {
	fields := []struct {
		name  string
		value float64
	}{
		{"Adam learning rate", s.LearningRate},
		{"Adam beta1", s.Beta1},
		{"Adam beta2", s.Beta2},
		{"Adam epsilon", s.Epsilon},
		{"Adam weight decay", s.WeightDecay},
	}
	for _, field := range fields {
		if err := validateFiniteFloat(field.name, field.value); err != nil {
			return err
		}
	}
	if s.LearningRate <= 0 || s.LearningRate > 1e30 {
		return fmt.Errorf("%w: Adam learning rate %g is out of range", errs.ErrInvalidArgument, s.LearningRate)
	}
	if s.Beta1 <= 0 || s.Beta1 >= 1 || s.Beta2 <= 0 || s.Beta2 >= 1 {
		return fmt.Errorf("%w: Adam beta values must be in (0,1), got beta1=%g beta2=%g", errs.ErrInvalidArgument, s.Beta1, s.Beta2)
	}
	if s.Epsilon <= 0 {
		return fmt.Errorf("%w: Adam epsilon %g must be positive", errs.ErrInvalidArgument, s.Epsilon)
	}
	if s.WeightDecay < 0 {
		return fmt.Errorf("%w: Adam weight decay %g must be non-negative", errs.ErrInvalidArgument, s.WeightDecay)
	}
	if s.AMSGrad {
		return fmt.Errorf("%w: Adam AMSGrad is unsupported", errs.ErrUnsupportedOperation)
	}
	if s.Maximize {
		return fmt.Errorf("%w: Adam maximize=true is unsupported", errs.ErrUnsupportedOperation)
	}
	return nil
}

// PyTorchOptimizerSupportDefinition mendokumentasikan status satu varian
// optimizer. Status menggambarkan subset konversi, bukan implementasi
// optimizer GoTorch secara umum.
type PyTorchOptimizerSupportDefinition struct {
	Optimizer string        `json:"optimizer"`
	Status    SupportStatus `json:"status"`
	Notes     string        `json:"notes"`
}

var pytorchOptimizerSupportMatrix = []PyTorchOptimizerSupportDefinition{
	{Optimizer: "sgd", Status: StatusExperimental, Notes: "Non-Nesterov, dampening 0, maximize=false, coupled weight decay."},
	{Optimizer: "sgd_nesterov", Status: StatusUnsupported, Notes: "Formula lookahead PyTorch berbeda dari GoTorch SGD saat ini."},
	{Optimizer: "adam", Status: StatusExperimental, Notes: "Coupled weight decay, AMSGrad=false, maximize=false, momen mentah dan step per parameter."},
	{Optimizer: "adamw", Status: StatusExperimental, Notes: "Decoupled weight decay, AMSGrad=false, maximize=false, momen mentah dan step per parameter."},
	{Optimizer: "adam_amsgrad", Status: StatusUnsupported, Notes: "Tidak ada representasi max exp_avg_sq di state native GoTorch."},
	{Optimizer: "sparse_gradient_optimizer", Status: StatusUnsupported, Notes: "Gradien sparse harus didensifikasi dan divalidasi oleh converter eksternal sebelum representasi ini dibuat."},
	{Optimizer: "heterogeneous_parameter_groups", Status: StatusUnsupported, Notes: "Satu representasi sanitasi hanya membawa satu konfigurasi; kelompok berbeda harus ditolak atau dikonversi sebagai run terpisah."},
}

// PyTorchOptimizerSupportMatrix mengembalikan salinan matriks dukungan optimizer.
func PyTorchOptimizerSupportMatrix() []PyTorchOptimizerSupportDefinition {
	result := make([]PyTorchOptimizerSupportDefinition, len(pytorchOptimizerSupportMatrix))
	copy(result, pytorchOptimizerSupportMatrix)
	return result
}

// NewSGDFromPyTorchState membuat SGD GoTorch yang siap dipakai dari state
// hasil sanitasi dan mengembalikan byte state native versi 1. Pemanggil
// bertanggung jawab menutup optimizer yang dikembalikan. Nama parameter
// harus menjadi nama kanonik yang sama dengan yang dipakai state converter.
func NewSGDFromPyTorchState(state PyTorchSGDState, parameters []optim.Param) (*optim.SGD, []byte, error) {
	if err := state.Validate(); err != nil {
		return nil, nil, err
	}
	counts, err := pytorchParameterCounts(parameters)
	if err != nil {
		return nil, nil, err
	}
	if state.Momentum == 0 {
		if len(state.Velocities) != 0 {
			return nil, nil, fmt.Errorf("%w: SGD velocity state requires momentum > 0", errs.ErrInvalidArgument)
		}
	} else {
		if err := validateExactStateKeys("SGD velocity", counts, state.Velocities); err != nil {
			return nil, nil, err
		}
		if err := validateVectorLengths("SGD velocity", counts, state.Velocities); err != nil {
			return nil, nil, err
		}
	}
	optimizer, err := optim.NewSGDWithState(optim.SGDConfig{
		LearningRate: state.LearningRate,
		Momentum:     state.Momentum,
		WeightDecay:  state.WeightDecay,
		Nesterov:     false,
	}, state.Velocities)
	if err != nil {
		return nil, nil, err
	}
	encoded, err := optimizer.MarshalState(parameters)
	if err != nil {
		_ = optimizer.Close()
		return nil, nil, err
	}
	return optimizer, encoded, nil
}

// NewAdamFromPyTorchState membuat Adam atau AdamW GoTorch yang siap dipakai
// dari momen mentah hasil sanitasi dan mengembalikan byte state native
// versi 1. Pemanggil bertanggung jawab menutup optimizer.
func NewAdamFromPyTorchState(state PyTorchAdamState, parameters []optim.Param) (*optim.Adam, []byte, error) {
	if err := state.Validate(); err != nil {
		return nil, nil, err
	}
	counts, err := pytorchParameterCounts(parameters)
	if err != nil {
		return nil, nil, err
	}
	if err := validateExactStateKeys("Adam step", counts, state.Steps); err != nil {
		return nil, nil, err
	}
	if err := validateExactStateKeys("Adam exp_avg", counts, state.ExpAvg); err != nil {
		return nil, nil, err
	}
	if err := validateExactStateKeys("Adam exp_avg_sq", counts, state.ExpAvgSq); err != nil {
		return nil, nil, err
	}
	if err := validateVectorLengths("Adam exp_avg", counts, state.ExpAvg); err != nil {
		return nil, nil, err
	}
	if err := validateVectorLengths("Adam exp_avg_sq", counts, state.ExpAvgSq); err != nil {
		return nil, nil, err
	}
	for _, name := range sortedParameterNames(counts) {
		if state.Steps[name] < 0 {
			return nil, nil, fmt.Errorf("%w: Adam step for %q must be non-negative", errs.ErrInvalidArgument, name)
		}
		for index, value := range state.ExpAvgSq[name] {
			if value < 0 {
				return nil, nil, fmt.Errorf("%w: Adam exp_avg_sq for %q value %d must be non-negative", errs.ErrInvalidArgument, name, index)
			}
		}
	}
	optimizer, err := optim.NewAdamWithState(optim.AdamConfig{
		LearningRate: state.LearningRate,
		Beta1:        state.Beta1,
		Beta2:        state.Beta2,
		Epsilon:      state.Epsilon,
		WeightDecay:  state.WeightDecay,
		AdamW:        state.AdamW,
	}, optim.AdamStateSnapshot{
		Steps:         state.Steps,
		FirstMoments:  state.ExpAvg,
		SecondMoments: state.ExpAvgSq,
	})
	if err != nil {
		return nil, nil, err
	}
	encoded, err := optimizer.MarshalState(parameters)
	if err != nil {
		_ = optimizer.Close()
		return nil, nil, err
	}
	return optimizer, encoded, nil
}

func pytorchParameterCounts(parameters []optim.Param) (map[string]int, error) {
	if len(parameters) == 0 {
		return nil, fmt.Errorf("%w: at least one parameter is required", errs.ErrInvalidArgument)
	}
	counts := make(map[string]int, len(parameters))
	for _, item := range parameters {
		if item.Name == "" || item.Parameter == nil {
			return nil, fmt.Errorf("%w: optimizer parameter name and value are required", errs.ErrInvalidArgument)
		}
		if _, duplicate := counts[item.Name]; duplicate {
			return nil, fmt.Errorf("%w: duplicate optimizer parameter %q", errs.ErrInvalidArgument, item.Name)
		}
		value := item.Parameter.Value()
		if value == nil {
			return nil, fmt.Errorf("%w: optimizer parameter %q has no value", errs.ErrInvalidState, item.Name)
		}
		metadata, err := value.Metadata()
		if err != nil {
			return nil, fmt.Errorf("parameter %q metadata: %w", item.Name, err)
		}
		if metadata.DType() != dtype.Float32 && metadata.DType() != dtype.Float64 {
			return nil, fmt.Errorf("%w: parameter %q dtype %s is unsupported by optimizer migration", errs.ErrUnsupportedDType, item.Name, metadata.DType())
		}
		count, err := metadata.Shape().Numel()
		if err != nil {
			return nil, fmt.Errorf("parameter %q shape: %w", item.Name, err)
		}
		if count < 0 || count > int64(math.MaxInt) {
			return nil, fmt.Errorf("%w: parameter %q element count overflows", errs.ErrShapeOverflow, item.Name)
		}
		counts[item.Name] = int(count)
	}
	return counts, nil
}

func sortedParameterNames(counts map[string]int) []string {
	names := make([]string, 0, len(counts))
	for name := range counts {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func validateExactStateKeys[V any](label string, counts map[string]int, values map[string]V) error {
	for _, name := range sortedParameterNames(counts) {
		if _, ok := values[name]; !ok {
			return fmt.Errorf("%w: %s state is missing parameter %q", errs.ErrInvalidArgument, label, name)
		}
	}
	unknown := make([]string, 0)
	for name := range values {
		if _, ok := counts[name]; !ok {
			unknown = append(unknown, name)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return fmt.Errorf("%w: %s state contains unknown parameter %q", errs.ErrInvalidArgument, label, unknown[0])
	}
	return nil
}

func validateVectorLengths(label string, counts map[string]int, values map[string][]float64) error {
	for _, name := range sortedParameterNames(counts) {
		if len(values[name]) != counts[name] {
			return fmt.Errorf("%w: %s state for %q has %d values, want %d", errs.ErrInvalidArgument, label, name, len(values[name]), counts[name])
		}
	}
	return nil
}

func validateFiniteFloat(field string, value float64) error {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return fmt.Errorf("%w: %s must be finite", errs.ErrInvalidArgument, field)
	}
	return nil
}
