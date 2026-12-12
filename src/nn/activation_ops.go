package nn

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func sigmoid(value float64) float64 {
	if value >= 0 {
		return 1 / (1 + math.Exp(-value))
	}
	exponent := math.Exp(value)
	return exponent / (1 + exponent)
}

func applyUnary(input tensorData, transform func(float64) float64) tensorData {
	values := make([]float64, len(input.values))
	for index, value := range input.values {
		values[index] = transform(value)
	}
	return input.withValues(values)
}

func reluForward(input tensorData) tensorData {
	return applyUnary(input, func(value float64) float64 {
		if value > 0 {
			return value
		}
		return 0
	})
}

func sigmoidForward(input tensorData) tensorData {
	return applyUnary(input, sigmoid)
}

func tanhForward(input tensorData) tensorData {
	return applyUnary(input, math.Tanh)
}

const geluScale = 0.7978845608028654
const geluCoefficient = 0.044715
const geluInvSqrtTwoPi = 0.3989422804014327

// geluExactForward is the erf form used by PyTorch nn.GELU() and ONNX
// Gelu(approximate="none"). Phi(x) is the standard normal CDF.
func geluExactForward(input tensorData) tensorData {
	return applyUnary(input, func(value float64) float64 {
		return 0.5 * value * (1 + math.Erf(value/math.Sqrt2))
	})
}

func geluExactPrime(value float64) float64 {
	cdf := 0.5 * (1 + math.Erf(value/math.Sqrt2))
	pdf := geluInvSqrtTwoPi * math.Exp(-0.5*value*value)
	return cdf + value*pdf
}

// geluTanhForward is the tanh approximation used by Hugging Face gelu_new /
// gelu_pytorch_tanh (GPT-2 and related checkpoints).
func geluTanhForward(input tensorData) tensorData {
	return applyUnary(input, func(value float64) float64 {
		cubic := value*value*value*geluCoefficient + value
		return 0.5 * value * (1 + math.Tanh(geluScale*cubic))
	})
}

func geluTanhPrime(value float64) float64 {
	cubic := value*value*value*geluCoefficient + value
	tangent := math.Tanh(geluScale * cubic)
	derivative := 1 - tangent*tangent
	return 0.5*(1+tangent) + 0.5*value*derivative*geluScale*(1+3*geluCoefficient*value*value)
}

func siluForward(input tensorData) tensorData {
	return applyUnary(input, func(value float64) float64 { return value * sigmoid(value) })
}

func reluBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	grad, input, err := readBackwardPair(gradOutput, inputs)
	if err != nil {
		return nil, err
	}
	values := make([]float64, len(grad.values))
	for index, value := range input.values {
		if value > 0 {
			values[index] = grad.values[index]
		}
	}
	return tensorResultsCtx(ctx, grad.withValues(values))
}

func sigmoidBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	grad, _, err := readBackwardPair(gradOutput, inputs)
	if err != nil {
		return nil, err
	}
	values, err := dataOf(output)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for index, value := range values.values {
		result[index] = grad.values[index] * value * (1 - value)
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func tanhBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, output *tensor.Tensor) ([]*tensor.Tensor, error) {
	grad, _, err := readBackwardPair(gradOutput, inputs)
	if err != nil {
		return nil, err
	}
	values, err := dataOf(output)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for index, value := range values.values {
		result[index] = grad.values[index] * (1 - value*value)
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func geluBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	grad, input, err := readBackwardPair(gradOutput, inputs)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for index, value := range input.values {
		result[index] = grad.values[index] * geluExactPrime(value)
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func geluTanhBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	grad, input, err := readBackwardPair(gradOutput, inputs)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for index, value := range input.values {
		result[index] = grad.values[index] * geluTanhPrime(value)
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func siluBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	grad, input, err := readBackwardPair(gradOutput, inputs)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for index, value := range input.values {
		activation := sigmoid(value)
		result[index] = grad.values[index] * activation * (1 + value*(1-activation))
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func softmaxProbs(input tensorData) (tensorData, tensorData, error) {
	rows, columns, err := rowColumns(input.dims)
	if err != nil {
		return tensorData{}, tensorData{}, err
	}
	if columns == 0 {
		return tensorData{}, tensorData{}, errs.ErrInvalidShape
	}
	probabilities := make([]float64, len(input.values))
	output := make([]float64, len(input.values))
	for row := 0; row < rows; row++ {
		start := row * columns
		maximum := math.Inf(-1)
		infCount := 0
		for column := 0; column < columns; column++ {
			value := input.values[start+column]
			if math.IsNaN(value) {
				// Baris NaN tidak memiliki distribusi yang
				// terdefinisi; menolak secara eksplisit alih-alih
				// menghasilkan uniform/NaN senyap bergantung posisi.
				return tensorData{}, tensorData{}, fmt.Errorf("%w: softmax input contains NaN", errs.ErrInvalidArgument)
			}
			if math.IsInf(value, 1) {
				infCount++
			}
			if value > maximum {
				maximum = value
			}
		}
		if infCount > 0 {
			// Semantik batas: entri +Inf berbagi probabilitas rata;
			// entri lain berprobabilitas 0 (log -Inf).
			for column := 0; column < columns; column++ {
				if math.IsInf(input.values[start+column], 1) {
					probabilities[start+column] = 1 / float64(infCount)
					output[start+column] = -math.Log(float64(infCount))
				} else {
					probabilities[start+column] = 0
					output[start+column] = math.Inf(-1)
				}
			}
			continue
		}
		if math.IsInf(maximum, -1) {
			for column := 0; column < columns; column++ {
				probabilities[start+column] = 1 / float64(columns)
				output[start+column] = -math.Log(float64(columns))
			}
			continue
		}
		var total float64
		for column := 0; column < columns; column++ {
			exponent := math.Exp(input.values[start+column] - maximum)
			probabilities[start+column] = exponent
			total += exponent
		}
		logTotal := math.Log(total)
		for column := 0; column < columns; column++ {
			probabilities[start+column] /= total
			// Log-probabilitas dari log-sum-exp langsung, bukan
			// log(probabilitas): probabilitas di bawah ~5e-324
			// underflow ke 0 dan log-nya menjadi -Inf padahal
			// log-probabilitas sejati finite (mis. -1000).
			output[start+column] = (input.values[start+column] - maximum) - logTotal
		}
	}
	return input.withValues(output), input.withValues(probabilities), nil
}

func softmaxForward(input tensorData) (tensorData, error) {
	_, probabilities, err := softmaxProbs(input)
	if err != nil {
		return tensorData{}, err
	}
	return probabilities, nil
}

func logSoftmaxForward(input tensorData) (tensorData, error) {
	output, _, err := softmaxProbs(input)
	if err != nil {
		return tensorData{}, err
	}
	return output, nil
}

func softmaxBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	grad, err := dataOf(gradOutput)
	if err != nil {
		return nil, err
	}
	input, err := dataOf(inputs[0])
	if err != nil {
		return nil, err
	}
	if err := requireSameDims(grad, input); err != nil {
		return nil, err
	}
	_, probabilities, err := softmaxProbs(input)
	if err != nil {
		return nil, err
	}
	rows, columns, err := rowColumns(input.dims)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for row := 0; row < rows; row++ {
		start := row * columns
		var dot float64
		for column := 0; column < columns; column++ {
			dot += grad.values[start+column] * probabilities.values[start+column]
		}
		for column := 0; column < columns; column++ {
			result[start+column] = probabilities.values[start+column] * (grad.values[start+column] - dot)
		}
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func logSoftmaxBackward(ctx context.Context, gradOutput *tensor.Tensor, inputs []*tensor.Tensor, _ *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(inputs) != 1 {
		return nil, errs.ErrInvalidArgument
	}
	grad, err := dataOf(gradOutput)
	if err != nil {
		return nil, err
	}
	input, err := dataOf(inputs[0])
	if err != nil {
		return nil, err
	}
	if err := requireSameDims(grad, input); err != nil {
		return nil, err
	}
	_, probabilities, err := softmaxProbs(input)
	if err != nil {
		return nil, err
	}
	rows, columns, err := rowColumns(input.dims)
	if err != nil {
		return nil, err
	}
	result := make([]float64, len(grad.values))
	for row := 0; row < rows; row++ {
		start := row * columns
		var upstream float64
		for column := 0; column < columns; column++ {
			upstream += grad.values[start+column]
		}
		for column := 0; column < columns; column++ {
			index := start + column
			result[index] = grad.values[index] - probabilities.values[index]*upstream
		}
	}
	return tensorResultsCtx(ctx, grad.withValues(result))
}

func scaleData(input tensorData, scale float64) tensorData {
	values := make([]float64, len(input.values))
	for index, value := range input.values {
		values[index] = value * scale
	}
	return input.withValues(values)
}

func scaleLastData(input, scale tensorData) (tensorData, error) {
	rows, columns, err := rowColumns(input.dims)
	if err != nil || len(scale.values) != columns {
		return tensorData{}, errs.ErrGradientShapeMismatch
	}
	values := make([]float64, len(input.values))
	for row := 0; row < rows; row++ {
		for column := 0; column < columns; column++ {
			values[row*columns+column] = input.values[row*columns+column] * scale.values[column]
		}
	}
	return input.withValues(values), nil
}

func concatTimeData(prefix, prompt tensorData) (tensorData, error) {
	batch, length, columns, err := concatLayout(prefix.dims, prompt.dims)
	if err != nil {
		return tensorData{}, err
	}
	promptLength := int(prompt.dims[0])
	values := make([]float64, batch*(length+promptLength)*columns)
	for row := 0; row < batch; row++ {
		copy(values[row*(length+promptLength)*columns:], prefix.values[row*length*columns:(row+1)*length*columns])
		for index := 0; index < promptLength; index++ {
			target := (row*(length+promptLength) + length + index) * columns
			copy(values[target:target+columns], prompt.values[index*columns:(index+1)*columns])
		}
	}
	return prefix.withValues(values).withDims([]int64{int64(batch), int64(length + promptLength), int64(columns)}), nil
}
