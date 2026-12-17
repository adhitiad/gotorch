package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GPTQPackedWeight adalah representasi packed inference-only satu bobot
// Linear GPTQ: kata qweight int32 asli, skala float32, zero point final yang
// sudah di-unpack [groups,out] (nil = simetris), dan g_idx opsional. Nilai
// dibangun sekali dari checkpoint, tidak menjadi nn.Parameter, dan tidak masuk
// autograd.
type GPTQPackedWeight struct {
	ctx   *gptqDecodeContext
	zeros []int32
}

// PackGPTQWeight memvalidasi checkpoint GPTQ (kontrak yang sama persis dengan
// DequantizeGPTQWeight) dan menyiapkan bobot packed. Varian di luar subset
// ditolak dengan error yang sama seperti dequantizer.
func PackGPTQWeight(qweight, qzeros, scales, gidx *tensor.Tensor, cfg GPTQConfig) (*GPTQPackedWeight, error) {
	c, err := newGPTQDecodeContext(qweight, qzeros, scales, gidx, cfg)
	if err != nil {
		return nil, err
	}
	p := &GPTQPackedWeight{ctx: c}
	if c.zeroValues != nil {
		p.zeros = make([]int32, c.groups*c.outFeatures)
		for g := int64(0); g < c.groups; g++ {
			for col := int64(0); col < c.outFeatures; col++ {
				p.zeros[g*c.outFeatures+col] = c.zeroPoint(g, col)
			}
		}
	}
	return p, nil
}

// dotSlot menghitung kontribusi satu elemen (row,col) dengan skala dan zero
// point yang sudah di-hoist.
func (p *GPTQPackedWeight) dotSlot(row, col int64, zp int32, sc float32, x []float32) float64 {
	c := p.ctx
	code := (uint32(c.qValues[(row/c.packFactor)*c.outFeatures+col]) >> (uint(c.bits) * uint(row%c.packFactor))) & c.valueMask
	wf := float32(int32(code)-zp) * sc
	return float64(wf) * float64(x[row])
}

// InFeatures melaporkan dimensi input bobot.
func (p *GPTQPackedWeight) InFeatures() int64 { return p.ctx.inFeatures }

// OutFeatures melaporkan dimensi output bobot.
func (p *GPTQPackedWeight) OutFeatures() int64 { return p.ctx.outFeatures }

// PackedBytes melaporkan ukuran data packed (qweight + skala + zero point
// final + g_idx bila ada).
func (p *GPTQPackedWeight) PackedBytes() int64 {
	c := p.ctx
	bytes := int64(4 * len(c.qValues))
	bytes += int64(4 * len(c.scaleValues))
	bytes += int64(4 * len(p.zeros))
	bytes += int64(4 * len(c.groupIndex))
	return bytes
}

// DenseBytes melaporkan ukuran bila bobot didekuantisasi penuh ke float32
// [out,in].
func (p *GPTQPackedWeight) DenseBytes() int64 {
	c := p.ctx
	return 4 * c.inFeatures * c.outFeatures
}

// MatVec menghitung y = W x dengan W [out,in] didekuantisasi on-the-fly.
// Semantik numerik sama dengan dequantize lalu matvec reference: bobot per
// elemen dibulatkan ke float32, akumulasi float64, output dibulatkan sekali.
// Input dan output dimiliki pemanggil; kernel tidak menahan slice.
func (p *GPTQPackedWeight) MatVec(x []float32, out []float32) error {
	c := p.ctx
	if int64(len(x)) != c.inFeatures || int64(len(out)) != c.outFeatures {
		return fmt.Errorf("%w: GPTQ packed matvec input %d/output %d, want %d/%d",
			errs.ErrInvalidArgument, len(x), len(out), c.inFeatures, c.outFeatures)
	}
	symmetric := int32(1) << uint(c.bits-1)
	for col := int64(0); col < c.outFeatures; col++ {
		var acc float64
		if c.groupIndex == nil {
			// Grup monoton: hoist skala dan zero point per grup, lalu unpack
			// per kata. Batas grup di dalam kata ditangani dengan memproses
			// slot tak-sejajar secara scalar, kata penuh sekali (satu load
			// untuk packFactor baris), dan sisa slot scalar.
			for g := int64(0); g < c.groups; g++ {
				zp := symmetric
				if p.zeros != nil {
					zp = p.zeros[g*c.outFeatures+col]
				}
				sc := c.scaleValues[g*c.outFeatures+col]
				start, end := g*c.groupSize, (g+1)*c.groupSize
				row := start
				for row < end && row%c.packFactor != 0 {
					acc += p.dotSlot(row, col, zp, sc, x)
					row++
				}
				for row+c.packFactor <= end {
					word := uint32(c.qValues[(row/c.packFactor)*c.outFeatures+col])
					for k := int64(0); k < c.packFactor; k++ {
						code := (word >> (uint(c.bits) * uint(k))) & c.valueMask
						wf := float32(int32(code)-zp) * sc
						acc += float64(wf) * float64(x[row+k])
					}
					row += c.packFactor
				}
				for row < end {
					acc += p.dotSlot(row, col, zp, sc, x)
					row++
				}
			}
		} else {
			for row := int64(0); row < c.inFeatures; row++ {
				g := c.groupOf(row)
				zp := symmetric
				if p.zeros != nil {
					zp = p.zeros[g*c.outFeatures+col]
				}
				wf := float32(int32(c.code(row, col))-zp) * c.scaleValues[g*c.outFeatures+col]
				acc += float64(wf) * float64(x[row])
			}
		}
		out[col] = float32(acc)
	}
	return nil
}
