package interop

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// parityTensor adalah tensor kecil hasil dekode payload artefak terkonversi
// ke float64 shapes-aman untuk probe paritas.
type parityTensor struct {
	rows int
	cols int
	data []float64
}

// decodeParityTensor mendekode payload SafeTensors satu tensor kanonik ke
// float64. Hanya dtype yang dipakai fixture paritas yang didukung.
func decodeParityTensor(t *testing.T, file *SafetensorsFile, tensor CanonicalTensor) parityTensor {
	t.Helper()
	raw, err := file.Bytes(tensor.Name)
	if err != nil {
		t.Fatalf("read tensor %q: %v", tensor.Name, err)
	}
	rows := 1
	cols := 1
	switch len(tensor.Shape) {
	case 0:
		rows, cols = 1, 1
	case 1:
		rows, cols = 1, int(tensor.Shape[0])
	case 2:
		rows, cols = int(tensor.Shape[0]), int(tensor.Shape[1])
	default:
		t.Fatalf("tensor %q shape %v unsupported by parity probe", tensor.Name, tensor.Shape)
	}
	count := rows * cols
	data := make([]float64, count)
	switch tensor.DType {
	case "float32":
		for i := 0; i < count; i++ {
			data[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:])))
		}
	case "float64":
		for i := 0; i < count; i++ {
			data[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
		}
	case "bfloat16":
		for i := 0; i < count; i++ {
			bits := uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16
			data[i] = float64(math.Float32frombits(bits))
		}
	case "float16":
		for i := 0; i < count; i++ {
			data[i] = halfToFloat64(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case "int64":
		for i := 0; i < count; i++ {
			data[i] = float64(int64(binary.LittleEndian.Uint64(raw[i*8:])))
		}
	case "int32":
		for i := 0; i < count; i++ {
			data[i] = float64(int32(binary.LittleEndian.Uint32(raw[i*4:])))
		}
	default:
		t.Fatalf("tensor %q dtype %q unsupported by parity probe", tensor.Name, tensor.DType)
	}
	return parityTensor{rows: rows, cols: cols, data: data}
}

func halfToFloat64(bits uint16) float64 {
	sign := float64(1)
	if bits>>15 != 0 {
		sign = -1
	}
	exp := int(bits>>10) & 0x1F
	mantissa := float64(bits & 0x3FF)
	switch {
	case exp == 0:
		return sign * math.Ldexp(mantissa/1024, -14)
	case exp == 0x1F:
		if mantissa == 0 {
			return sign * math.Inf(1)
		}
		return math.NaN()
	default:
		return sign * math.Ldexp(1+mantissa/1024, exp-15)
	}
}

func (x parityTensor) gatherRows(ids []int) parityTensor {
	out := parityTensor{rows: len(ids), cols: x.cols, data: make([]float64, len(ids)*x.cols)}
	for r, id := range ids {
		copy(out.data[r*x.cols:], x.data[id*x.cols:(id+1)*x.cols])
	}
	return out
}

func (x parityTensor) scaleColumns(vector []float64) parityTensor {
	out := parityTensor{rows: x.rows, cols: x.cols, data: make([]float64, len(x.data))}
	for i, value := range x.data {
		out.data[i] = value * vector[i%x.cols]
	}
	return out
}

// matmulTransposedB menghitung x @ bᵀ dengan b berbentuk [n, k].
func matmulTransposedB(x, b parityTensor) parityTensor {
	out := parityTensor{rows: x.rows, cols: b.rows, data: make([]float64, x.rows*b.rows)}
	for i := 0; i < x.rows; i++ {
		for j := 0; j < b.rows; j++ {
			sum := 0.0
			for k := 0; k < x.cols; k++ {
				sum += x.data[i*x.cols+k] * b.data[j*b.cols+k]
			}
			out.data[i*b.rows+j] = sum
		}
	}
	return out
}

func (x parityTensor) firstColumns(count int) parityTensor {
	out := parityTensor{rows: x.rows, cols: count, data: make([]float64, x.rows*count)}
	for i := 0; i < x.rows; i++ {
		copy(out.data[i*count:], x.data[i*x.cols:i*x.cols+count])
	}
	return out
}

func compareParityOutput(t *testing.T, got []float64, expectedJSON string) {
	t.Helper()
	var want []float64
	if err := json.Unmarshal([]byte(expectedJSON), &want); err != nil {
		t.Fatalf("parse pinned reference output: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("probe output has %d values, reference has %d", len(got), len(want))
	}
	for i := range want {
		tolerance := 1e-12 + 1e-12*math.Abs(want[i])
		if math.Abs(got[i]-want[i]) > tolerance {
			t.Fatalf("probe output[%d] = %.17g, reference %.17g exceeds tolerance %.3g", i, got[i], want[i], tolerance)
		}
	}
}

func convertedTensorsByName(t *testing.T, tensors []CanonicalTensor, outputPath string, limits SafetensorsLimits) map[string]parityTensor {
	t.Helper()
	file, err := ReadSafetensorsFile(outputPath, limits)
	if err != nil {
		t.Fatalf("read converted safetensors: %v", err)
	}
	out := make(map[string]parityTensor, len(tensors))
	for _, tensor := range tensors {
		out[tensor.Name] = decodeParityTensor(t, file, tensor)
	}
	return out
}

// TestT40ParityProbesMatchSourceFrameworkReferences adalah bukti paritas
// model tingkat probe untuk Definition of Done TASK_40: probe forward kecil
// yang didefinisikan eksak dihitung dari artefak SafeTensors hasil konversi
// oleh Go dan dibandingkan dengan referensi yang dihitung framework sumber
// (tools/*/parity_probe.py, akumulasi float64) dalam toleransi 1e-12.
// Ini mengungkap paritas komputasi fixture yang terdefinisi, bukan paritas
// arsitektur model penuh atau paritas terhadap checkpoint dunia nyata;
// promosi semacam itu tetap milik TASK_43.
func TestT40ParityProbesMatchSourceFrameworkReferences(t *testing.T) {
	t.Run("pytorch", func(t *testing.T) {
		dir := filepath.Join("testdata", "pytorch-checkpoint")
		recordData, err := os.ReadFile(filepath.Join(dir, "state_dict.conversion.json"))
		if err != nil {
			t.Fatalf("read record: %v", err)
		}
		limits := DefaultArtifactContractLimits()
		record, err := ParsePyTorchConversionRecord(recordData, limits)
		if err != nil {
			t.Fatalf("parse record: %v", err)
		}
		outputPath := filepath.Join(dir, "state_dict.safetensors")
		if _, err := VerifyPyTorchConversionRecord(*record, filepath.Join(dir, "state_dict.pt"), outputPath, DefaultPyTorchConversionVerificationOptions()); err != nil {
			t.Fatalf("verify conversion: %v", err)
		}
		tensors := convertedTensorsByName(t, record.TensorManifest.Tensors, outputPath, DefaultSafetensorsLimits())
		hidden := tensors["model.embed_tokens.weight"].gatherRows([]int{0, 2}).scaleColumns(tensors["model.norm.weight"].data)
		projected := matmulTransposedB(hidden, tensors["model.layers.0.self_attn.q_proj.weight"])
		logits := matmulTransposedB(projected, tensors["model.lm_head.weight"])
		compareParityOutput(t, logits.data, `[0.13875000413507227, 0.43125000977888706, 0.7237500160746277, 1.0162500249780715, 0.7687500181607902, 2.3437500368803743, 3.918750060722232, 5.493750105053187]`)
	})

	frameworkProbes := []struct {
		dir      string
		probe    func(t *testing.T, tensors map[string]parityTensor) []float64
		expected string
	}{
		{
			dir: "tensorflow-checkpoint",
			probe: func(t *testing.T, tensors map[string]parityTensor) []float64 {
				hidden := tensors["model.embed_tokens"].gatherRows([]int{0, 1}).scaleColumns(tensors["model.norm"].data)
				head := matmulTransposedB(hidden, tensors["model.lm_head"])
				qOut := matmulTransposedB(hidden.firstColumns(2), tensors["model.layers.0.q_proj"])
				return append(append([]float64{}, head.data...), qOut.data...)
			},
			expected: `[0.6450000322610143, 0.8100000084936618, 2.160000083744526, 2.7299999994039528, 0.018750000279396772, 0.05625000083819032, 0.07500000111758709, 0.3000000063329935]`,
		},
		{
			dir: "jax-checkpoint",
			probe: func(t *testing.T, tensors map[string]parityTensor) []float64 {
				kernel := tensors["dense.kernel"] // [4,3]
				bias := tensors["dense.bias"].data
				x := []float64{1.0, 0.5, -1.0, 2.0}
				dense := make([]float64, 3)
				for j := 0; j < 3; j++ {
					sum := bias[j]
					for k := 0; k < 4; k++ {
						sum += x[k] * kernel.data[k*kernel.cols+j]
					}
					dense[j] = sum
				}
				mean := (dense[0] + dense[1] + dense[2]) / 3
				variance := 0.0
				for _, value := range dense {
					variance += (value - mean) * (value - mean)
				}
				variance /= 3
				denominator := math.Sqrt(variance + 1e-6)
				scale := tensors["norm.scale"].data
				normBias := tensors["norm.bias"].data
				normalized := make([]float64, 3)
				for i := range dense {
					normalized[i] = (dense[i]-mean)/denominator*scale[i] + normBias[i]
				}
				q := tensors["q_proj.kernel"] // [2,2]
				qOut := make([]float64, 2)
				for j := 0; j < 2; j++ {
					qOut[j] = normalized[0]*q.data[j*q.cols] + normalized[1]*q.data[j*q.cols+1]
				}
				return append(normalized, qOut...)
			},
			expected: `[-1.2247302233901958, 9.733278867902399e-08, 1.224730126057406, 1.2166598584877999e-08, -0.3061825193477532]`,
		},
		{
			dir: "mlx-checkpoint",
			probe: func(t *testing.T, tensors map[string]parityTensor) []float64 {
				hidden := tensors["model.embed_tokens.weight"].gatherRows([]int{1, 3}).scaleColumns(tensors["model.norm.weight"].data)
				return matmulTransposedB(hidden, tensors["model.layers.0.self_attn.q_proj.weight"]).data
			},
			expected: `[0.3250000011175871, 1.0375000089406967, 1.7500000167638063, 0.737500011920929, 2.4625000208616257, 4.187500029802322]`,
		},
	}
	options := DefaultFrameworkConversionVerificationOptions()
	fixtures := goldenFrameworkFixtures()
	byDir := make(map[string]frameworkGoldenFixture, len(fixtures))
	for _, fixture := range fixtures {
		byDir[fixture.dir] = fixture
	}
	for _, tc := range frameworkProbes {
		t.Run(tc.dir, func(t *testing.T) {
			fixture := byDir[tc.dir]
			dir := filepath.Join("testdata", fixture.dir)
			recordData, err := os.ReadFile(filepath.Join(dir, "model.conversion.json"))
			if err != nil {
				t.Fatalf("read record: %v", err)
			}
			record, err := ParseFrameworkConversionRecord(recordData, options.Limits)
			if err != nil {
				t.Fatalf("parse record: %v", err)
			}
			outputPath := filepath.Join(dir, "model.safetensors")
			sourceDir := filepath.Join(dir, fixture.sourceSubdir)
			if _, err := VerifyFrameworkConversionRecord(*record, sourceDir, outputPath, options); err != nil {
				t.Fatalf("verify conversion: %v", err)
			}
			tensors := convertedTensorsByName(t, record.TensorManifest.Tensors, outputPath, options.SafetensorsLimits)
			compareParityOutput(t, tc.probe(t, tensors), tc.expected)
		})
	}
}
