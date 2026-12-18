package quantization

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// AWQConfig mendeskripsikan subset AWQ GEMM yang didekode
// DequantizeAWQWeight. Hanya layout GEMM yang didukung: varian GEMV,
// GEMV-fast/llm-awq, dan marlin memiliki urutan lane berbeda dan ditolak
// secara eksplisit melalui bidang Packing, bukan ditebak dari bentuk.
type AWQConfig struct {
	Bits      int `json:"bits"`
	GroupSize int `json:"group_size"`
	// Packing menyatakan varian packing checkpoint: "" atau "gemm" untuk
	// subset yang diimplementasikan. Varian "gemv", "gemv-fast"/"llm-awq",
	// dan "marlin"/"awq_marlin" memakai urutan lane berbeda dan ditolak
	// secara eksplisit agar tidak tertukar tafsir dengan packing GEMM.
	Packing string `json:"packing,omitempty"`
}

// awqPackOrder4 adalah urutan interleave lane INT4 AWQ: lane terpaket l
// menyimpan kolom keluaran asli awqPackOrder4[l] dalam blok delapan kolom.
var awqPackOrder4 = [8]int{0, 2, 4, 6, 1, 3, 5, 7}

// awqInversePackOrder4 adalah argsort dari awqPackOrder4: untuk kolom asli
// ke-o dalam blok, lane terpaketnya adalah awqInversePackOrder4[o].
var awqInversePackOrder4 = [8]int{0, 4, 1, 5, 2, 6, 3, 7}

// DequantizeAWQWeight mendekode satu bobot Linear AWQ GEMM menjadi tensor
// float32 [out, in] siap nn.Linear.
//
// Tata letak subset ini (format "gemm"):
//   - qweight int32 [in, out/packFactor], packFactor = 32/bits, terpaket
//     sepanjang sumbu output. Untuk bits=4 lane dalam satu kata
//     diinterleave [0,2,4,6,1,3,5,7]; bits 2 dan 8 memakai urutan alami.
//   - qzeros int32 [groups, out/packFactor] dengan packing yang sama;
//     nilai zero point disimpan apa adanya (tanpa offset +1 ala GPTQ).
//   - scales float16/float32 [groups, out], groups = in/groupSize.
//
// Hasil adalah (code - zero) * scale per elemen, ditranspos ke [out, in].
// Ownership: hasil adalah owned (pemanggil menutupnya tepat sekali);
// tensor input adalah borrowed (tidak pernah ditutup fungsi ini dan
// tidak boleh disimpan melewati masa pakai pemiliknya). Bila error,
// tidak ada tensor yang dikembalikan dan tidak ada state yang ter-commit.
// awqDecodeContext adalah hasil validasi bersama jalur dequantize dan packed.
type awqDecodeContext struct {
	bits        int
	packFactor  int64
	valueMask   uint32
	inFeatures  int64
	outFeatures int64
	packedOut   int64
	groupSize   int64
	groups      int64
	qValues     []int32
	zeroValues  []int32
	scaleValues []float32
	// laneOffset memetakan lane terpaket -> offset kolom asli dalam blok.
	laneOffset []int64
}

// unpackLane mengekstrak nilai lane dari kata terpaket.
func (c *awqDecodeContext) unpackLane(word int32, lane int64) int32 {
	return int32((uint32(word) >> (uint(c.bits) * uint(lane))) & c.valueMask)
}

// laneForOffset memetakan offset kolom asli -> lane terpaket (inverse dari
// laneOffset).
func awqLaneForOffset(bits int, offset int64) int64 {
	if bits == 4 {
		return int64(awqInversePackOrder4[offset])
	}
	return offset
}

// newAWQDecodeContext memvalidasi seluruh input AWQ dan menyiapkan data
// decode. Semua penolakan varian terjadi di sini sehingga jalur dequantize
// dan packed tidak pernah lebih longgar satu sama lain.
func newAWQDecodeContext(qweight, qzeros, scales *tensor.Tensor, cfg AWQConfig) (*awqDecodeContext, error) {
	switch packing := strings.ToLower(strings.TrimSpace(cfg.Packing)); packing {
	case "", "gemm":
	default:
		return nil, fmt.Errorf("%w: AWQ packing %q is unsupported; only the GEMM packing subset is implemented (GEMV/GEMV-fast/marlin variants use a different lane order)", errs.ErrUnsupportedOperation, cfg.Packing)
	}
	if cfg.Bits != 2 && cfg.Bits != 4 && cfg.Bits != 8 {
		return nil, fmt.Errorf("%w: AWQ bits %d is unsupported; only the GEMM 2/4/8-bit subset is implemented", errs.ErrUnsupportedOperation, cfg.Bits)
	}
	if qweight == nil || qzeros == nil || scales == nil {
		return nil, fmt.Errorf("%w: AWQ qweight, qzeros, and scales are required", errs.ErrInvalidArgument)
	}
	c := &awqDecodeContext{
		bits:       cfg.Bits,
		packFactor: int64(32 / cfg.Bits),
		valueMask:  uint32(1<<uint(cfg.Bits) - 1),
	}
	qDims, err := gptqTensorDims("qweight", qweight)
	if err != nil {
		return nil, err
	}
	if len(qDims) != 2 {
		return nil, fmt.Errorf("%w: AWQ qweight rank %d, want 2", errs.ErrInvalidArgument, len(qDims))
	}
	c.inFeatures, c.packedOut = qDims[0], qDims[1]
	c.outFeatures = c.packedOut * c.packFactor
	if c.inFeatures <= 0 || c.packedOut <= 0 {
		return nil, fmt.Errorf("%w: AWQ qweight shape %v is invalid", errs.ErrInvalidArgument, qDims)
	}
	c.groupSize = int64(cfg.GroupSize)
	if cfg.GroupSize == -1 {
		c.groupSize = c.inFeatures
	}
	if c.groupSize <= 0 || c.inFeatures%c.groupSize != 0 {
		return nil, fmt.Errorf("%w: AWQ group size %d does not divide input features %d", errs.ErrInvalidArgument, cfg.GroupSize, c.inFeatures)
	}
	c.groups = c.inFeatures / c.groupSize
	if c.scaleValues, err = gptqScaleValues("AWQ", scales, c.groups, c.outFeatures); err != nil {
		return nil, err
	}
	if c.qValues, err = tensor.Read[int32](qweight); err != nil {
		return nil, fmt.Errorf("AWQ qweight: %w", err)
	}
	zDims, err := gptqTensorDims("qzeros", qzeros)
	if err != nil {
		return nil, err
	}
	if len(zDims) != 2 || zDims[0] != c.groups || zDims[1] != c.packedOut {
		return nil, fmt.Errorf("%w: AWQ qzeros shape %v, want [%d %d]", errs.ErrInvalidArgument, zDims, c.groups, c.packedOut)
	}
	if c.zeroValues, err = tensor.Read[int32](qzeros); err != nil {
		return nil, fmt.Errorf("AWQ qzeros: %w", err)
	}
	// laneOffset[lane] = offset kolom asli.
	c.laneOffset = make([]int64, c.packFactor)
	for offset := int64(0); offset < c.packFactor; offset++ {
		c.laneOffset[awqLaneForOffset(c.bits, offset)] = offset
	}
	return c, nil
}

func DequantizeAWQWeight(qweight, qzeros, scales *tensor.Tensor, cfg AWQConfig) (*tensor.Tensor, error) {
	c, err := newAWQDecodeContext(qweight, qzeros, scales, cfg)
	if err != nil {
		return nil, err
	}
	outCount, err := checkedFloat32Count(c.outFeatures, c.inFeatures, "AWQ dequantize")
	if err != nil {
		return nil, err
	}
	out := make([]float32, outCount)
	for inRow := int64(0); inRow < c.inFeatures; inRow++ {
		group := inRow / c.groupSize
		for outCol := int64(0); outCol < c.outFeatures; outCol++ {
			block := outCol / c.packFactor
			lane := awqLaneForOffset(c.bits, outCol%c.packFactor)
			code := c.unpackLane(c.qValues[inRow*c.packedOut+block], lane)
			zero := c.unpackLane(c.zeroValues[group*c.packedOut+block], lane)
			scale := c.scaleValues[group*c.outFeatures+outCol]
			out[outCol*c.inFeatures+inRow] = float32(code-zero) * scale
		}
	}
	return tensor.From(out, c.outFeatures, c.inFeatures)
}
