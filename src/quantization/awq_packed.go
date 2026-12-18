package quantization

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// AWQPackedWeight adalah representasi packed inference-only satu bobot
// Linear AWQ GEMM: kata qweight/qzeros asli, skala float32, dan konteks
// decode tervalidasi. Dibangun sekali, bukan nn.Parameter, tidak masuk
// autograd.
type AWQPackedWeight struct {
	ctx *awqDecodeContext
}

// PackAWQWeight memvalidasi checkpoint AWQ (kontrak sama persis dengan
// DequantizeAWQWeight) dan menyiapkan bobot packed.
func PackAWQWeight(qweight, qzeros, scales *tensor.Tensor, cfg AWQConfig) (*AWQPackedWeight, error) {
	c, err := newAWQDecodeContext(qweight, qzeros, scales, cfg)
	if err != nil {
		return nil, err
	}
	return &AWQPackedWeight{ctx: c}, nil
}

// InFeatures melaporkan dimensi input bobot.
func (p *AWQPackedWeight) InFeatures() int64 { return p.ctx.inFeatures }

// OutFeatures melaporkan dimensi output bobot.
func (p *AWQPackedWeight) OutFeatures() int64 { return p.ctx.outFeatures }

// PackedBytes melaporkan ukuran data packed (qweight + qzeros + skala).
func (p *AWQPackedWeight) PackedBytes() int64 {
	c := p.ctx
	return int64(4 * (len(c.qValues) + len(c.zeroValues) + len(c.scaleValues)))
}

// DenseBytes melaporkan ukuran bila didekuantisasi penuh ke float32 [out,in].
func (p *AWQPackedWeight) DenseBytes() int64 {
	return 4 * p.ctx.inFeatures * p.ctx.outFeatures
}

// MatVec menghitung y = W x dengan W [out,in] didekuantisasi on-the-fly.
// Semantik numerik sama dengan dequantize lalu matvec reference: bobot per
// elemen dibulatkan ke float32, akumulasi float64 urutan inRow menaik, output
// dibulatkan sekali. Kata qweight/qzeros di-unpack sekali per blok.
func (p *AWQPackedWeight) MatVec(x []float32, out []float32) error {
	c := p.ctx
	if int64(len(x)) != c.inFeatures || int64(len(out)) != c.outFeatures {
		return fmt.Errorf("%w: AWQ packed matvec input %d/output %d, want %d/%d",
			errs.ErrInvalidArgument, len(x), len(out), c.inFeatures, c.outFeatures)
	}
	acc := make([]float64, c.outFeatures)
	for inRow := int64(0); inRow < c.inFeatures; inRow++ {
		group := inRow / c.groupSize
		xv := float64(x[inRow])
		qBase := inRow * c.packedOut
		zBase := group * c.packedOut
		sBase := group * c.outFeatures
		for block := int64(0); block < c.packedOut; block++ {
			qWord := c.qValues[qBase+block]
			zWord := c.zeroValues[zBase+block]
			colBase := block * c.packFactor
			for lane := int64(0); lane < c.packFactor; lane++ {
				code := c.unpackLane(qWord, lane)
				zero := c.unpackLane(zWord, lane)
				outCol := colBase + c.laneOffset[lane]
				wf := float32(code-zero) * c.scaleValues[sBase+outCol]
				acc[outCol] += float64(wf) * xv
			}
		}
	}
	for j := range acc {
		out[j] = float32(acc[j])
	}
	return nil
}
