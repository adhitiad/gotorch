package quantization

import (
	"fmt"
	"math/bits"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
)

// Kernel fused dekuantisasi+matmul untuk proyeksi linear weight-only.
// Berbeda dengan jalur dekuantisasi penuh, kernel ini tidak pernah
// mematerialisasi matriks bobot dense: kode dibaca langsung di inner loop
// dan skala diterapkan secara terfaktor — per baris keluaran untuk format
// affine per-channel, per segmen blok untuk format blocked NF4/FP4.
// Akumulasi internal memakai float64 untuk f32 maupun f64.

type fusedFloat interface{ float32 | float64 }

func fusedMulOK(a, b int64) bool {
	if a <= 0 || b <= 0 {
		return false
	}
	hi, _ := bits.Mul64(uint64(a), uint64(b))
	return hi == 0
}

func validateFusedDims(op string, xLen, outLen int, batch, inDim, outDim int64) error {
	if !fusedMulOK(batch, inDim) || !fusedMulOK(batch, outDim) || !fusedMulOK(inDim, outDim) {
		return fmt.Errorf("%w: %s dimensions overflow: batch=%d in=%d out=%d", errs.ErrInvalidArgument, op, batch, inDim, outDim)
	}
	if int64(xLen) != batch*inDim {
		return fmt.Errorf("%w: %s input length %d, want %d", errs.ErrInvalidArgument, op, xLen, batch*inDim)
	}
	if int64(outLen) != batch*outDim {
		return fmt.Errorf("%w: %s output length %d, want %d", errs.ErrInvalidArgument, op, outLen, batch*outDim)
	}
	return nil
}

// validateFusedNonAlias menolak slice input/output yang backing array-nya
// tumpang tindih. Kernel menulis output per baris sambil masih membaca
// baris input yang sama; alias parsial (mis. out = x[1:]) akan menimpa
// elemen input yang belum dibaca.
func validateFusedNonAlias[T fusedFloat](op string, x, out []T) error {
	if len(x) == 0 || len(out) == 0 {
		return nil
	}
	a0 := uintptr(unsafe.Pointer(unsafe.SliceData(x)))
	a1 := a0 + uintptr(len(x))*unsafe.Sizeof(x[0])
	b0 := uintptr(unsafe.Pointer(unsafe.SliceData(out)))
	b1 := b0 + uintptr(len(out))*unsafe.Sizeof(out[0])
	if a0 < b1 && b0 < a1 {
		return fmt.Errorf("%w: %s input and output slices overlap", errs.ErrInvalidArgument, op)
	}
	return nil
}

// FusedMatMulInt8PerRow menghitung out[b,i] = scale[i] * (Σ_j code[i,j]*x[b,j]
// − zp[i]*Σ_j x[b,j]) dengan code int8 bertanda. x adalah [batch,inDim],
// out adalah [batch,outDim], codes adalah [outDim,inDim].
func FusedMatMulInt8PerRow[T fusedFloat](x []T, batch, inDim, outDim int64, codes []byte, scales []float64, zeroPoints []int64, out []T) error {
	if err := validateFusedDims("int8 fused matmul", len(x), len(out), batch, inDim, outDim); err != nil {
		return err
	}
	if err := validateFusedNonAlias("int8 fused matmul", x, out); err != nil {
		return err
	}
	if int64(len(codes)) != inDim*outDim || int64(len(scales)) != outDim || int64(len(zeroPoints)) != outDim {
		return fmt.Errorf("%w: int8 fused matmul codes/scales/zp lengths mismatch", errs.ErrInvalidArgument)
	}
	for b := int64(0); b < batch; b++ {
		xRow := x[b*inDim : (b+1)*inDim]
		var sumX float64
		for _, v := range xRow {
			sumX += float64(v)
		}
		outRow := out[b*outDim : (b+1)*outDim]
		for i := int64(0); i < outDim; i++ {
			codeRow := codes[i*inDim : (i+1)*inDim]
			var acc float64
			for j, c := range codeRow {
				acc += float64(int8(c)) * float64(xRow[j])
			}
			outRow[i] = T(scales[i] * (acc - float64(zeroPoints[i])*sumX))
		}
	}
	return nil
}

// FusedMatMulInt8PerRowTranspose menghitung gradien input
// dx[b,j] = Σ_i dy[b,i] * scale[i] * (code[i,j] − zp[i]).
func FusedMatMulInt8PerRowTranspose[T fusedFloat](dy []T, batch, inDim, outDim int64, codes []byte, scales []float64, zeroPoints []int64, dx []T) error {
	if err := validateFusedDims("int8 fused transpose", len(dy), len(dx), batch, outDim, inDim); err != nil {
		return err
	}
	if err := validateFusedNonAlias("int8 fused transpose", dy, dx); err != nil {
		return err
	}
	if int64(len(codes)) != inDim*outDim || int64(len(scales)) != outDim || int64(len(zeroPoints)) != outDim {
		return fmt.Errorf("%w: int8 fused transpose codes/scales/zp lengths mismatch", errs.ErrInvalidArgument)
	}
	for b := int64(0); b < batch; b++ {
		dyRow := dy[b*outDim : (b+1)*outDim]
		dxRow := make([]float64, inDim)
		for i := int64(0); i < outDim; i++ {
			coeff := float64(dyRow[i]) * scales[i]
			if coeff == 0 {
				continue
			}
			codeRow := codes[i*inDim : (i+1)*inDim]
			for j, c := range codeRow {
				dxRow[j] += coeff * float64(int8(c))
			}
			constTerm := coeff * float64(zeroPoints[i])
			if constTerm != 0 {
				for j := range dxRow {
					dxRow[j] -= constTerm
				}
			}
		}
		outRow := dx[b*inDim : (b+1)*inDim]
		for j, v := range dxRow {
			outRow[j] = T(v)
		}
	}
	return nil
}

func int4PackedLen(numel int64) int64 { return (numel + 1) / 2 }

func int4CodeValue(packed []byte, idx int64) int64 {
	b := packed[idx/2]
	if idx%2 == 0 {
		return int64(b>>4) - 8
	}
	return int64(b&0x0F) - 8
}

// FusedMatMulInt4PerRow menghitung proyeksi dengan kode int4 terpack
// (nilai kode = nibble − 8), skala dan titik-nol per baris keluaran.
func FusedMatMulInt4PerRow[T fusedFloat](x []T, batch, inDim, outDim int64, packed []byte, scales []float64, zeroPoints []int64, out []T) error {
	if err := validateFusedDims("int4 fused matmul", len(x), len(out), batch, inDim, outDim); err != nil {
		return err
	}
	if err := validateFusedNonAlias("int4 fused matmul", x, out); err != nil {
		return err
	}
	numel := inDim * outDim
	if int64(len(packed)) != int4PackedLen(numel) || int64(len(scales)) != outDim || int64(len(zeroPoints)) != outDim {
		return fmt.Errorf("%w: int4 fused matmul packed/scales/zp lengths mismatch", errs.ErrInvalidArgument)
	}
	for b := int64(0); b < batch; b++ {
		xRow := x[b*inDim : (b+1)*inDim]
		var sumX float64
		for _, v := range xRow {
			sumX += float64(v)
		}
		outRow := out[b*outDim : (b+1)*outDim]
		for i := int64(0); i < outDim; i++ {
			base := i * inDim
			var acc float64
			for j := int64(0); j < inDim; j++ {
				acc += float64(int4CodeValue(packed, base+j)) * float64(xRow[j])
			}
			outRow[i] = T(scales[i] * (acc - float64(zeroPoints[i])*sumX))
		}
	}
	return nil
}

// FusedMatMulInt4PerRowTranspose menghitung gradien input untuk format int4.
func FusedMatMulInt4PerRowTranspose[T fusedFloat](dy []T, batch, inDim, outDim int64, packed []byte, scales []float64, zeroPoints []int64, dx []T) error {
	if err := validateFusedDims("int4 fused transpose", len(dy), len(dx), batch, outDim, inDim); err != nil {
		return err
	}
	if err := validateFusedNonAlias("int4 fused transpose", dy, dx); err != nil {
		return err
	}
	numel := inDim * outDim
	if int64(len(packed)) != int4PackedLen(numel) || int64(len(scales)) != outDim || int64(len(zeroPoints)) != outDim {
		return fmt.Errorf("%w: int4 fused transpose packed/scales/zp lengths mismatch", errs.ErrInvalidArgument)
	}
	for b := int64(0); b < batch; b++ {
		dyRow := dy[b*outDim : (b+1)*outDim]
		dxRow := make([]float64, inDim)
		for i := int64(0); i < outDim; i++ {
			coeff := float64(dyRow[i]) * scales[i]
			if coeff == 0 {
				continue
			}
			base := i * inDim
			for j := int64(0); j < inDim; j++ {
				dxRow[j] += coeff * float64(int4CodeValue(packed, base+j))
			}
			constTerm := coeff * float64(zeroPoints[i])
			if constTerm != 0 {
				for j := range dxRow {
					dxRow[j] -= constTerm
				}
			}
		}
		outRow := dx[b*inDim : (b+1)*inDim]
		for j, v := range dxRow {
			outRow[j] = T(v)
		}
	}
	return nil
}

func blockedNumBlocks(numel, blockSize int64) int64 {
	return blockedCeilBlocks(numel, blockSize)
}

func validateBlocked(op string, packed []byte, absmaxes []float32, inDim, outDim, blockSize int64) error {
	if blockSize <= 0 {
		return fmt.Errorf("%w: %s block size must be positive, got %d", errs.ErrInvalidArgument, op, blockSize)
	}
	numel := inDim * outDim
	if int64(len(packed)) != int4PackedLen(numel) || int64(len(absmaxes)) != blockedNumBlocks(numel, blockSize) {
		return fmt.Errorf("%w: %s packed/absmax lengths mismatch", errs.ErrInvalidArgument, op)
	}
	return nil
}

func fusedBlockedMatMul[T fusedFloat](op string, x []T, batch, inDim, outDim int64, packed []byte, absmaxes []float32, blockSize int64, table *[16]float32, out []T) error {
	if err := validateFusedDims(op, len(x), len(out), batch, inDim, outDim); err != nil {
		return err
	}
	if err := validateFusedNonAlias(op, x, out); err != nil {
		return err
	}
	if err := validateBlocked(op, packed, absmaxes, inDim, outDim, blockSize); err != nil {
		return err
	}
	for b := int64(0); b < batch; b++ {
		xRow := x[b*inDim : (b+1)*inDim]
		outRow := out[b*outDim : (b+1)*outDim]
		for i := int64(0); i < outDim; i++ {
			base := i * inDim
			var total float64
			for j := int64(0); j < inDim; {
				global := base + j
				block := global / blockSize
				segEnd := (block+1)*blockSize - base
				if segEnd > inDim {
					segEnd = inDim
				}
				var acc float64
				for ; j < segEnd; j++ {
					idx := base + j
					var nib uint8
					by := packed[idx/2]
					if idx%2 == 0 {
						nib = by >> 4
					} else {
						nib = by & 0x0F
					}
					acc += float64(table[nib]) * float64(xRow[j])
				}
				total += float64(absmaxes[block]) * acc
			}
			outRow[i] = T(total)
		}
	}
	return nil
}

func fusedBlockedTranspose[T fusedFloat](op string, dy []T, batch, inDim, outDim int64, packed []byte, absmaxes []float32, blockSize int64, table *[16]float32, dx []T) error {
	if err := validateFusedDims(op, len(dy), len(dx), batch, outDim, inDim); err != nil {
		return err
	}
	if err := validateFusedNonAlias(op, dy, dx); err != nil {
		return err
	}
	if err := validateBlocked(op, packed, absmaxes, inDim, outDim, blockSize); err != nil {
		return err
	}
	for b := int64(0); b < batch; b++ {
		dyRow := dy[b*outDim : (b+1)*outDim]
		dxRow := make([]float64, inDim)
		for i := int64(0); i < outDim; i++ {
			coeff := float64(dyRow[i])
			if coeff == 0 {
				continue
			}
			base := i * inDim
			for j := int64(0); j < inDim; j++ {
				idx := base + j
				var nib uint8
				by := packed[idx/2]
				if idx%2 == 0 {
					nib = by >> 4
				} else {
					nib = by & 0x0F
				}
				dxRow[j] += coeff * float64(absmaxes[idx/blockSize]) * float64(table[nib])
			}
		}
		outRow := dx[b*inDim : (b+1)*inDim]
		for j, v := range dxRow {
			outRow[j] = T(v)
		}
	}
	return nil
}

func nf4Table() [16]float32 {
	var table [16]float32
	for i := range table {
		table[i] = nf4NibbleToFloat32(uint8(i))
	}
	return table
}

func fp4Table() [16]float32 {
	var table [16]float32
	for i := range table {
		table[i] = fp4NibbleToFloat32(uint8(i))
	}
	return table
}

// FusedMatMulNF4Blocked menghitung proyeksi bobot NF4 blocked tanpa
// mematerialisasi bobot dense.
func FusedMatMulNF4Blocked[T fusedFloat](x []T, batch, inDim, outDim int64, packed []byte, absmaxes []float32, blockSize int64, out []T) error {
	table := nf4Table()
	return fusedBlockedMatMul("nf4 fused matmul", x, batch, inDim, outDim, packed, absmaxes, blockSize, &table, out)
}

// FusedMatMulNF4BlockedTranspose menghitung gradien input untuk NF4 blocked.
func FusedMatMulNF4BlockedTranspose[T fusedFloat](dy []T, batch, inDim, outDim int64, packed []byte, absmaxes []float32, blockSize int64, dx []T) error {
	table := nf4Table()
	return fusedBlockedTranspose("nf4 fused transpose", dy, batch, inDim, outDim, packed, absmaxes, blockSize, &table, dx)
}

// FusedMatMulFP4Blocked menghitung proyeksi bobot FP4 blocked tanpa
// mematerialisasi bobot dense.
func FusedMatMulFP4Blocked[T fusedFloat](x []T, batch, inDim, outDim int64, packed []byte, absmaxes []float32, blockSize int64, out []T) error {
	table := fp4Table()
	return fusedBlockedMatMul("fp4 fused matmul", x, batch, inDim, outDim, packed, absmaxes, blockSize, &table, out)
}

// FusedMatMulFP4BlockedTranspose menghitung gradien input untuk FP4 blocked.
func FusedMatMulFP4BlockedTranspose[T fusedFloat](dy []T, batch, inDim, outDim int64, packed []byte, absmaxes []float32, blockSize int64, dx []T) error {
	table := fp4Table()
	return fusedBlockedTranspose("fp4 fused transpose", dy, batch, inDim, outDim, packed, absmaxes, blockSize, &table, dx)
}
