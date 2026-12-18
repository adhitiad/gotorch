package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// EXL2PackedWeight adalah representasi packed inference-only satu bobot
// Linear EXL2: bitstream q_weight, skala terpaket, dan permutasi baris yang
// sudah divalidasi. Dibangun sekali, bukan nn.Parameter, tidak masuk autograd.
type EXL2PackedWeight struct {
	ctx *exl2DecodeContext
	// scales adalah skala efektif [groups, out] float32 yang sudah dihitung
	// sekali (termasuk pembulatan half), sehingga loop GEMV tidak mengulang
	// konversi half per elemen.
	scales []float32
}

// PackEXL2Weight memvalidasi checkpoint EXL2 (kontrak sama persis dengan
// DequantizeEXL2Weight) dan menyiapkan bobot packed tanpa materialisasi dense.
// Skala per (grup, kolom) dihitung dan divalidasi di sini.
func PackEXL2Weight(qweight, qscale, qscaleMax, qgroups, qinvperm *tensor.Tensor, cfg EXL2Config) (*EXL2PackedWeight, error) {
	c, err := exl2Context(qweight, qscale, qscaleMax, qgroups, qinvperm, cfg)
	if err != nil {
		return nil, err
	}
	p := &EXL2PackedWeight{ctx: c, scales: make([]float32, int64(len(c.groups))*c.outFeatures)}
	for g := range c.groups {
		for col := int64(0); col < c.outFeatures; col++ {
			scale, err := c.groupScale(g, col)
			if err != nil {
				return nil, err
			}
			p.scales[int64(g)*c.outFeatures+col] = scale
		}
	}
	return p, nil
}

// InFeatures melaporkan dimensi input bobot.
func (p *EXL2PackedWeight) InFeatures() int64 { return p.ctx.inFeatures }

// OutFeatures melaporkan dimensi output bobot.
func (p *EXL2PackedWeight) OutFeatures() int64 { return p.ctx.outFeatures }

// PackedBytes melaporkan ukuran data packed yang ditahan (bitstream, skala
// efektif, permutasi, dan metadata grup).
func (p *EXL2PackedWeight) PackedBytes() int64 {
	c := p.ctx
	return int64(4*len(c.qwValues)) + int64(4*len(p.scales)) +
		int64(8*len(c.originalOfPermuted)) + int64(len(c.groups))*32
}

// DenseBytes melaporkan ukuran bila didekuantisasi penuh ke float32 [out,in].
func (p *EXL2PackedWeight) DenseBytes() int64 {
	return 4 * p.ctx.inFeatures * p.ctx.outFeatures
}

// MatVec menghitung y = W x dengan W [out,in] didekuantisasi on-the-fly.
// Bobot per elemen dibulatkan ke float32 seperti dequantizer, akumulasi
// float64, output dibulatkan sekali. Loop membaca bitstream dan skala secara
// berurutan per baris terpermutasi; hasil setara dequantized dalam toleransi
// terdokumentasi (urutan penjumlahan berbeda, bukan bitwise).
func (p *EXL2PackedWeight) MatVec(x []float32, out []float32) error {
	c := p.ctx
	if int64(len(x)) != c.inFeatures || int64(len(out)) != c.outFeatures {
		return fmt.Errorf("%w: EXL2 packed matvec input %d/output %d, want %d/%d",
			errs.ErrInvalidArgument, len(x), len(out), c.inFeatures, c.outFeatures)
	}
	acc := make([]float64, c.outFeatures)
	for groupIndex, group := range c.groups {
		scaleBase := int64(groupIndex) * c.outFeatures
		for localRow := int64(0); localRow < group.size; localRow++ {
			bitPos := localRow * group.bits
			wordIndex := group.startRow + bitPos/32
			shift := uint(bitPos % 32)
			base := wordIndex * c.paddedOut
			crosses := shift+uint(group.bits) > 32 && wordIndex+1 < group.startRow+group.packedRows
			original := c.originalOfPermuted[group.permutedStart+localRow]
			xv := float64(x[original])
			for col := int64(0); col < c.outFeatures; col++ {
				value := (uint32(c.qwValues[base+col]) >> shift) & group.mask
				if crosses {
					value |= (uint32(c.qwValues[base+c.paddedOut+col]) << (32 - shift)) & group.mask
				}
				wf := float32(int32(value)-group.zeroPoint) * p.scales[scaleBase+col]
				acc[col] += float64(wf) * xv
			}
		}
	}
	for j := range acc {
		out[j] = float32(acc[j])
	}
	return nil
}
