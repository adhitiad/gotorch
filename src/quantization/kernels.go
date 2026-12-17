// Package quantization menyediakan skema kuantisasi, metadata skala/titik-nol,
// dan kebijakan pembulatan untuk representasi bobot dan aktivasi dalam presisi
// rendah. Semua konversi bersifat eksplisit: tidak ada konversi tipe diam-diam.
package quantization

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// scaledScaleProductFloat32 menghitung acc * scaleA * scaleB sebagai
// float32 tanpa pernah membentuk produk skala mentah: skala
// terdekomposisi menjadi mantissa x 2^eksponen (Frexp) sehingga
// produk skala 1e40 tidak overflow ke +Inf pada float32 sebelum
// pembatalan dengan acc == 0 (regresi B7: 0 * Inf = NaN).
func scaledScaleProductFloat32(acc, scaleA, scaleB float64) float32 {
	if acc == 0 {
		return 0
	}
	mA, eA := math.Frexp(scaleA)
	mB, eB := math.Frexp(scaleB)
	return float32(math.Ldexp(acc*(mA*mB), eA+eB))
}

// QuantizedMatMul melakukan perkalian matriks terkuantisasi: C = A * B
// di mana A dan B adalah tensor int2D int8. Output adalah tensor float32
// yang mewakili hasilnya dalam domain float (akumulasi dalam float32 untuk
// menghindari overflow). Skala output = skalaA * skalaB.
func QuantizedMatMul(a, b *tensor.Tensor, paramsA, paramsB QuantParams) (*tensor.Tensor, error) {
	if a == nil || b == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := paramsA.Validate(); err != nil {
		return nil, err
	}
	if err := paramsB.Validate(); err != nil {
		return nil, err
	}
	metaA, err := a.Metadata()
	if err != nil {
		return nil, err
	}
	metaB, err := b.Metadata()
	if err != nil {
		return nil, err
	}
	if metaA.DType() != dtype.Int8 || metaB.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: quantized matmul requires int8 tensors, got %s and %s", errs.ErrUnsupportedDType, metaA.DType(), metaB.DType())
	}
	dimsA := metaA.Shape().Dims()
	dimsB := metaB.Shape().Dims()
	if len(dimsA) != 2 || len(dimsB) != 2 {
		return nil, fmt.Errorf("%w: quantized matmul requires 2-D tensors, got %d-D and %d-D", errs.ErrInvalidShape, len(dimsA), len(dimsB))
	}
	if dimsA[1] != dimsB[0] {
		return nil, fmt.Errorf("%w: matmul dimension mismatch: %d != %d", errs.ErrInvalidShape, dimsA[1], dimsB[0])
	}

	valuesA, err := tensor.Read[int8](a)
	if err != nil {
		return nil, err
	}
	valuesB, err := tensor.Read[int8](b)
	if err != nil {
		return nil, err
	}

	M := dimsA[0]
	K := dimsA[1]
	N := dimsB[1]

	// Dapatkan skala per channel untuk A (axis=0) dan B (axis=1) jika per_channel.
	scalesA, zpsA, err := kernelChannelParams(paramsA, M, "A")
	if err != nil {
		return nil, err
	}
	scalesB, zpsB, err := kernelChannelParams(paramsB, N, "B")
	if err != nil {
		return nil, err
	}

	outputDims := []int64{M, N}
	outCount, err := checkedFloat32Count(M, N, "quantized matmul")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)

	// Reformulasi aljabar agar dot product bisa integer:
	//   Σ (a−zpA)(b−zpB) = Σ a·b − zpA·colSumB − zpB·rowSumA + K·zpA·zpB
	// B dipaket transposed [N,K] supaya baris Bt_j kontigu untuk dot vektor,
	// sekaligus menghitung colSumB_j. rowSumA dihitung sekali.
	bt := make([]int8, N*K)
	colSumB := make([]int64, N)
	for k := int64(0); k < K; k++ {
		base := k * N
		for j := int64(0); j < N; j++ {
			v := valuesB[base+j]
			bt[j*K+k] = v
			colSumB[j] += int64(v)
		}
	}
	rowSumA := make([]int64, M)
	for i := int64(0); i < M; i++ {
		var sum int64
		row := valuesA[i*K : (i+1)*K]
		for _, v := range row {
			sum += int64(v)
		}
		rowSumA[i] = sum
	}

	for i := int64(0); i < M; i++ {
		scaleA := scalesA[i]
		zpA := zpsA[i]
		aRow := valuesA[i*K : (i+1)*K]
		for j := int64(0); j < N; j++ {
			scaleB := scalesB[j]
			zpB := zpsB[j]
			// Dot int8 eksak (int64) lalu koreksi zero-point dalam float64
			// dari komponen integer eksak; zp tidak dibatasi rentang oleh
			// validasi, jadi koreksi float64 menghindari overflow int64.
			sab := dotInt8Scalar(aRow, bt[j*K:(j+1)*K])
			acc := float64(sab) -
				float64(zpA)*float64(colSumB[j]) -
				float64(zpB)*float64(rowSumA[i]) +
				float64(K)*float64(zpA)*float64(zpB)
			out[i*N+j] = scaledScaleProductFloat32(acc, scaleA, scaleB)
		}
	}

	outTensor, err := tensor.NewTensor(dtype.Float32, outputDims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(outTensor, out); err != nil {
		outTensor.Close()
		return nil, err
	}
	return outTensor, nil
}

// kernelChannelParams mengembalikan skala dan titik-nol per saluran untuk
// kernel matmul. Untuk per_tensor, mengembalikan slice yang diisi dengan
// satu nilai yang sama. Untuk per_channel, panjang Scales/ZeroPoints
// wajib sama dengan numChannels (Validate generik hanya memeriksa
// non-kosong dan selaras, bukan kesesuaian terhadap bentuk tensor).
// Skema none/per_block ditolak eksplisit alih-alih diam-diam memakai
// skala 1.0 atau mem-panic pada indeks di luar rentang.
func kernelChannelParams(params QuantParams, numChannels int64, what string) ([]float64, []int64, error) {
	switch params.Scheme {
	case SchemePerTensor:
		scales := make([]float64, numChannels)
		zps := make([]int64, numChannels)
		for i := int64(0); i < numChannels; i++ {
			scales[i] = params.Scales[0]
			zps[i] = params.ZeroPoints[0]
		}
		return scales, zps, nil
	case SchemePerChannel:
		if int64(len(params.Scales)) != numChannels || int64(len(params.ZeroPoints)) != numChannels {
			return nil, nil, fmt.Errorf("%w: quantized matmul operand %s per_channel scales/zero points %d/%d != channels %d",
				errs.ErrInvalidArgument, what, len(params.Scales), len(params.ZeroPoints), numChannels)
		}
		return params.Scales, params.ZeroPoints, nil
	default:
		return nil, nil, fmt.Errorf("%w: quantized matmul operand %s scheme %q is not supported (want per_tensor or per_channel)",
			errs.ErrUnsupportedOperation, what, params.Scheme)
	}
}

// QuantizedAdd melakukan penambahan terkuantisasi: C = A + B
// di mana A dan B adalah tensor int8 dengan bentuk yang sama. Output adalah
// tensor int8 dengan skala output = skalaA (asumsi skala sama).
func QuantizedAdd(a, b *tensor.Tensor, paramsA, paramsB QuantParams) (*tensor.Tensor, error) {
	if a == nil || b == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := paramsA.Validate(); err != nil {
		return nil, err
	}
	if err := paramsB.Validate(); err != nil {
		return nil, err
	}
	metaA, err := a.Metadata()
	if err != nil {
		return nil, err
	}
	metaB, err := b.Metadata()
	if err != nil {
		return nil, err
	}
	if metaA.DType() != dtype.Int8 || metaB.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: quantized add requires int8 tensors", errs.ErrUnsupportedDType)
	}
	dimsA := metaA.Shape().Dims()
	dimsB := metaB.Shape().Dims()
	if len(dimsA) != len(dimsB) {
		return nil, fmt.Errorf("%w: tensor shape mismatch", errs.ErrInvalidShape)
	}
	for i := range dimsA {
		if dimsA[i] != dimsB[i] {
			return nil, fmt.Errorf("%w: tensor shape mismatch at dim %d", errs.ErrInvalidShape, i)
		}
	}

	numel, err := metaA.Numel()
	if err != nil {
		return nil, err
	}
	valuesA, err := tensor.Read[int8](a)
	if err != nil {
		return nil, err
	}
	valuesB, err := tensor.Read[int8](b)
	if err != nil {
		return nil, err
	}

	if paramsA.Scheme != SchemePerTensor || paramsB.Scheme != SchemePerTensor {
		return nil, fmt.Errorf("%w: quantized add requires per_tensor parameters, got %q and %q",
			errs.ErrUnsupportedOperation, paramsA.Scheme, paramsB.Scheme)
	}

	// Skala output: gunakan skala A (asumsi skala sama atau A adalah dominan).
	scaleA := paramsA.Scales[0]
	zpA := paramsA.ZeroPoints[0]
	scaleB := paramsB.Scales[0]
	zpB := paramsB.ZeroPoints[0]

	// Rasio terhadap skala A dihitung dalam bentuk terfaktor
	// diffA + diffB*(scaleB/scaleA) dengan rasio skala via Frexp:
	// cast float32 lama overflow ke +Inf/underflow ke 0 untuk skala
	// float64 ekstrem yang sah (regresi B5).
	mA, eA := math.Frexp(scaleA)
	mB, eB := math.Frexp(scaleB)
	out := make([]int8, numel)
	for i := int64(0); i < numel; i++ {
		diffA := float64(valuesA[i]) - float64(zpA)
		diffB := float64(valuesB[i]) - float64(zpB)
		ratio := diffA + math.Ldexp(diffB*(mB/mA), eB-eA)
		// Kuantisasi kembali ke int8 dengan skala A.
		q := saturateQuantizeRatio(ratio, zpA)
		if q < Int8Min {
			q = Int8Min
		}
		if q > Int8Max {
			q = Int8Max
		}
		out[i] = int8(q)
	}

	outTensor, err := tensor.NewTensor(dtype.Int8, dimsA...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(outTensor, out); err != nil {
		outTensor.Close()
		return nil, err
	}
	return outTensor, nil
}

// QuantizedMul melakukan perkalian terkuantisasi: C = A * B
// di mana A dan B adalah tensor int8 dengan bentuk yang sama. Output adalah
// tensor int8 dengan skala output = skalaA * skalaB.
func QuantizedMul(a, b *tensor.Tensor, paramsA, paramsB QuantParams) (*tensor.Tensor, error) {
	if a == nil || b == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := paramsA.Validate(); err != nil {
		return nil, err
	}
	if err := paramsB.Validate(); err != nil {
		return nil, err
	}
	metaA, err := a.Metadata()
	if err != nil {
		return nil, err
	}
	metaB, err := b.Metadata()
	if err != nil {
		return nil, err
	}
	if metaA.DType() != dtype.Int8 || metaB.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: quantized mul requires int8 tensors", errs.ErrUnsupportedDType)
	}
	dimsA := metaA.Shape().Dims()
	dimsB := metaB.Shape().Dims()
	if len(dimsA) != len(dimsB) {
		return nil, fmt.Errorf("%w: tensor shape mismatch", errs.ErrInvalidShape)
	}
	for i := range dimsA {
		if dimsA[i] != dimsB[i] {
			return nil, fmt.Errorf("%w: tensor shape mismatch at dim %d", errs.ErrInvalidShape, i)
		}
	}

	numel, err := metaA.Numel()
	if err != nil {
		return nil, err
	}
	valuesA, err := tensor.Read[int8](a)
	if err != nil {
		return nil, err
	}
	valuesB, err := tensor.Read[int8](b)
	if err != nil {
		return nil, err
	}

	if paramsA.Scheme != SchemePerTensor || paramsB.Scheme != SchemePerTensor {
		return nil, fmt.Errorf("%w: quantized mul requires per_tensor parameters, got %q and %q",
			errs.ErrUnsupportedOperation, paramsA.Scheme, paramsB.Scheme)
	}
	zpA := paramsA.ZeroPoints[0]
	zpB := paramsB.ZeroPoints[0]

	// Skala saling meniadakan secara eksak pada rasio output:
	// ((diffA*scaleA)*(diffB*scaleB)) / (scaleA*scaleB) = diffA*diffB.
	// Bentuk terfaktor ini tidak pernah membentuk produk/rasio skala
	// mentah yang dapat overflow/underflow (regresi B5).
	out := make([]int8, numel)
	for i := int64(0); i < numel; i++ {
		diffA := float64(valuesA[i]) - float64(zpA)
		diffB := float64(valuesB[i]) - float64(zpB)
		// Kuantisasi kembali ke int8 dengan skala output.
		q := saturateRoundToInt64(diffA * diffB)
		if q < Int8Min {
			q = Int8Min
		}
		if q > Int8Max {
			q = Int8Max
		}
		out[i] = int8(q)
	}

	outTensor, err := tensor.NewTensor(dtype.Int8, dimsA...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(outTensor, out); err != nil {
		outTensor.Close()
		return nil, err
	}
	return outTensor, nil
}

// QuantizedMatMulBlockwise melakukan perkalian matriks terkuantisasi dengan
// skala blockwise: C = A * B, di mana A adalah [M, K] int8 dan B adalah [K, N]
// int8. Setiap elemen dikuantisasi dengan skala blockwise-nya sendiri. Output
// adalah tensor float32 [M, N]. Akumulasi dilakukan dalam float32 untuk
// stabilitas numerik.
func QuantizedMatMulBlockwise(a, b *tensor.Tensor, paramsA, paramsB BlockWeightQuantParams) (*tensor.Tensor, error) {
	if a == nil || b == nil {
		return nil, errs.ErrInvalidArgument
	}
	metaA, err := a.Metadata()
	if err != nil {
		return nil, err
	}
	metaB, err := b.Metadata()
	if err != nil {
		return nil, err
	}
	if metaA.DType() != dtype.Int8 || metaB.DType() != dtype.Int8 {
		return nil, fmt.Errorf("%w: quantized matmul requires int8 tensors, got %s and %s", errs.ErrUnsupportedDType, metaA.DType(), metaB.DType())
	}
	dimsA := metaA.Shape().Dims()
	dimsB := metaB.Shape().Dims()
	if len(dimsA) != 2 || len(dimsB) != 2 {
		return nil, fmt.Errorf("%w: quantized matmul requires 2-D tensors, got %d-D and %d-D", errs.ErrInvalidShape, len(dimsA), len(dimsB))
	}
	if dimsA[1] != dimsB[0] {
		return nil, fmt.Errorf("%w: matmul dimension mismatch: %d != %d", errs.ErrInvalidShape, dimsA[1], dimsB[0])
	}

	M := dimsA[0]
	K := dimsA[1]
	N := dimsB[1]

	if err := paramsA.Validate(M, K); err != nil {
		return nil, err
	}
	if err := paramsB.Validate(K, N); err != nil {
		return nil, err
	}

	valuesA, err := tensor.Read[int8](a)
	if err != nil {
		return nil, err
	}
	valuesB, err := tensor.Read[int8](b)
	if err != nil {
		return nil, err
	}

	numBlocksNA := paramsA.NumBlocksN(K)
	numBlocksNB := paramsB.NumBlocksN(N)

	outputDims := []int64{M, N}
	outCount, err := checkedFloat32Count(M, N, "quantized matmul")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)

	for i := int64(0); i < M; i++ {
		blockIA := i / paramsA.BlockM
		for j := int64(0); j < N; j++ {
			blockJB := j / paramsB.BlockN
			var acc float64
			for k := int64(0); k < K; k++ {
				blockKA := k / paramsA.BlockN
				blockKB := k / paramsB.BlockM

				blockIdxA := blockIA*numBlocksNA + blockKA
				blockIdxB := blockKB*numBlocksNB + blockJB

				scaleA := paramsA.Scales[blockIdxA]
				zpA := paramsA.ZeroPoints[blockIdxA]
				scaleB := paramsB.Scales[blockIdxB]
				zpB := paramsB.ZeroPoints[blockIdxB]

				qa := float64(valuesA[i*K+k]) - float64(zpA)
				qb := float64(valuesB[k*N+j]) - float64(zpB)
				// Produk skala per suku difaktorkan via Frexp agar
				// tidak overflow ke +Inf pada float32 (kelas B7).
				mA, eA := math.Frexp(scaleA)
				mB, eB := math.Frexp(scaleB)
				acc += math.Ldexp(qa*qb*(mA*mB), eA+eB)
			}
			out[i*N+j] = float32(acc)
		}
	}

	outTensor, err := tensor.NewTensor(dtype.Float32, outputDims...)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(outTensor, out); err != nil {
		outTensor.Close()
		return nil, err
	}
	return outTensor, nil
}
