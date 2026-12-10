package interop

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/quantization"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CheckpointLoadMode menyatakan kebijakan kelengkapan kunci saat
// perakitan checkpoint. Nilai nol berarti strict, sehingga perilaku
// lama builder tidak berubah tanpa opsi eksplisit.
type CheckpointLoadMode string

const (
	// CheckpointLoadStrict menolak missing, unexpected, unmapped,
	// duplikat, dan target duplikat sebelum model diterbitkan.
	CheckpointLoadStrict CheckpointLoadMode = "strict"
	// CheckpointLoadPermissive hanya mengizinkan tensor ekstra yang
	// tidak dikenal untuk diabaikan secara eksplisit: missing tetap
	// gagal, duplikat tetap gagal, dan parameter yang tidak cocok
	// tetap gagal. Mode ini tidak pernah menginisialisasi parameter
	// pretrained yang hilang secara diam-diam.
	CheckpointLoadPermissive CheckpointLoadMode = "permissive"
)

// String mengembalikan nama kanonik mode muat checkpoint.
func (m CheckpointLoadMode) String() string { return string(m) }

// Normalized mengembalikan mode efektif: kosong berarti strict.
// Nilai lain yang tidak dikenal ditolak.
func (m CheckpointLoadMode) Normalized() (CheckpointLoadMode, error) {
	switch m {
	case "":
		return CheckpointLoadStrict, nil
	case CheckpointLoadStrict, CheckpointLoadPermissive:
		return m, nil
	default:
		return "", fmt.Errorf("%w: unknown checkpoint load mode %q", errs.ErrInvalidArgument, string(m))
	}
}

// ResolveCheckpointTiedWeights menetapkan mode tied/untied dari tiga
// sumber dengan presedens tetap:
//  1. override pemanggil (TieWeights) menang;
//  2. nilai tie_word_embeddings config bila dinyatakan eksplisit;
//  3. ketiadaan lm_head.weight pada checkpoint.
//
// Tied yang dikombinasikan dengan lm_head.weight yang hadir adalah
// konflik dan selalu error; tidak ada resolusi senyap.
func ResolveCheckpointTiedWeights(hasConfigTie bool, configTie bool, checkpointHasLMHead bool, override *bool) (bool, error) {
	tied := !checkpointHasLMHead
	if hasConfigTie {
		tied = configTie
	}
	if override != nil {
		tied = *override
	}
	if tied && checkpointHasLMHead {
		return false, fmt.Errorf("%w: checkpoint contains lm_head.weight but tied weights were resolved; load untied or remove the tie", errs.ErrInvalidArgument)
	}
	return tied, nil
}

// ExpectedCheckpointKeys menurunkan nama kunci sumber HF yang
// diharapkan dari peta nama parameter logis model, terurut deterministik.
// Parameter lm_head.weight hanya diharapkan pada mode untied; pada mode
// tied ia adalah alias embedding, bukan kunci checkpoint tersendiri.
// Nama kanonik yang dihasilkan selalu memakai prefix "model." kecuali
// lm_head.weight. Pemetaan sebaliknya (MapDecoderOnlyKey) juga menerima
// alias tanpa prefix "model." pada saat load, tetapi himpunan expected
// yang ketat ini tidak bergantung pada alias tersebut.
func ExpectedCheckpointKeys(parameterNameMap map[string]string, tied bool) ([]string, error) {
	expected := make([]string, 0, len(parameterNameMap))
	for logical := range parameterNameMap {
		if tied && logical == "lm_head.weight" {
			continue
		}
		hfName, ok := HFKeyForLogical(logical)
		if !ok {
			return nil, fmt.Errorf("%w: no Hugging Face key for logical parameter %q", errs.ErrInvalidState, logical)
		}
		expected = append(expected, hfName)
	}
	sort.Strings(expected)
	return expected, nil
}

// CheckpointDTypeConversionAllowed menyatakan kebijakan konversi dtype
// bobot dari checkpoint ke dtype target model. Model nn/transformer
// hanya mewujudkan Float32/Float64, jadi hanya sumber float yang dapat
// dikonversi secara eksplisit ke salah satunya yang diizinkan; dtype
// lain (termasuk integer untuk parameter bobot) selalu ditolak.
func CheckpointDTypeConversionAllowed(source dtype.DType, target dtype.DType) bool {
	if !source.Valid() || !target.Valid() {
		return false
	}
	switch target {
	case dtype.Float32:
		switch source {
		case dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64:
			return true
		}
	case dtype.Float64:
		switch source {
		case dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64:
			return true
		}
	}
	return false
}

func formatCheckpointNameList(names []string) string {
	if len(names) <= 5 {
		return fmt.Sprintf("%v", names)
	}
	return fmt.Sprintf("%v ... (+%d more)", names[:5], len(names)-5)
}

func convertWeightTensor(value *tensor.Tensor, target dtype.DType) (*tensor.Tensor, bool, error) {
	meta, err := value.Metadata()
	if err != nil {
		return nil, false, err
	}
	source := meta.DType()
	if source == target {
		return value, false, nil
	}
	if !CheckpointDTypeConversionAllowed(source, target) {
		return nil, false, fmt.Errorf("%w: cannot convert weight dtype %s to %s", errs.ErrUnsupportedDType, source, target)
	}
	switch target {
	case dtype.Float32:
		switch source {
		case dtype.Float16, dtype.BFloat16:
			converted, err := quantization.ConvertTensorToFloat32(value)
			return converted, err == nil, err
		case dtype.Float64:
			values, err := tensor.Read[float64](value)
			if err != nil {
				return nil, false, err
			}
			converted := make([]float32, len(values))
			for i, v := range values {
				converted[i] = float32(v)
			}
			out, err := tensor.From(converted, meta.Shape().Dims()...)
			return out, err == nil, err
		}
	case dtype.Float64:
		switch source {
		case dtype.Float16, dtype.BFloat16:
			converted, err := quantization.ConvertTensorToFloat64(value)
			return converted, err == nil, err
		case dtype.Float32:
			values, err := tensor.Read[float32](value)
			if err != nil {
				return nil, false, err
			}
			converted := make([]float64, len(values))
			for i, v := range values {
				converted[i] = float64(v)
			}
			out, err := tensor.From(converted, meta.Shape().Dims()...)
			return out, err == nil, err
		}
	}
	return nil, false, fmt.Errorf("%w: cannot convert weight dtype %s to %s", errs.ErrUnsupportedDType, source, target)
}
