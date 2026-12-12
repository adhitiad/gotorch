package transformer

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// QuantizationReport merangkum hasil kuantisasi satu model decoder-only.
type QuantizationReport struct {
	// ReplacedProjectors adalah jumlah proyektor attention/FFN yang
	// diganti representasi terkuantisasi.
	ReplacedProjectors int
	// BytesBefore/BytesAfter adalah total byte bobot proyektor yang
	// diganti (sebelum: tensor bobot float; sesudah: kode+skala+titik-nol,
	// bias tidak berubah dan tidak dihitung).
	BytesBefore int64
	BytesAfter  int64
	// SkippedLMHead true bila model memiliki LM head untied yang sengaja
	// tidak dikuantisasi oleh jalur ini.
	SkippedLMHead bool
	// SkippedTiedLMHead true bila LM head tied (berbagi embedding) sehingga
	// kuantisasi head akan merusak sharing.
	SkippedTiedLMHead bool
}

func tensorPayloadBytes(t *tensor.Tensor) int64 {
	if t == nil {
		return 0
	}
	meta, err := t.Metadata()
	if err != nil {
		return 0
	}
	numel, err := meta.Numel()
	if err != nil {
		return 0
	}
	size, err := meta.DType().Size()
	if err != nil || size <= 0 || numel <= 0 {
		return 0
	}
	if numel > math.MaxInt64/size {
		return math.MaxInt64
	}
	return numel * size
}

func linearWeightBytes(l *nn.Linear) int64 {
	if l == nil || l.Weight == nil {
		return 0
	}
	return tensorPayloadBytes(l.Weight.Value())
}

// QuantizeDecoderOnlyModel mengganti semua proyektor Linear pada attention
// dan FFN setiap blok decoder dengan representasi weight-only
// terkuantisasi, secara in-place dan atomik pada kegagalan persiapan:
// bila satu proyektor tidak dapat dikuantisasi, kurasi tidak dimulai dan
// model dikembalikan tidak berubah. Norm, embedding, dan LM head tidak
// dikuantisasi oleh jalur ini (LM head dilaporkan sebagai skipped).
// Proyektor custom non-Linear ditolak eksplisit karena penggantian mereka
// tidak dapat dijamin setara.
func QuantizeDecoderOnlyModel(model *DecoderOnlyModel, cfg QuantizedLinearConfig) (reportOut *QuantizationReport, retErr error) {
	if model == nil || model.ModuleBase == nil {
		return nil, fmt.Errorf("%w: nil decoder-only model", errs.ErrInvalidArgument)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	prepared := make(map[Projector]*QuantizedLinear)
	slotCounts := make(map[Projector]int)
	swappedIn := make(map[*QuantizedLinear]bool)
	defer func() {
		if retErr != nil {
			for _, q := range prepared {
				if !swappedIn[q] {
					_ = q.Close()
				}
			}
		}
	}()
	report := &QuantizationReport{}
	var prepareErr error
	prepare := func(p Projector) {
		if prepareErr != nil || p == nil {
			return
		}
		slotCounts[p]++
		if slotCounts[p] > 1 {
			prepareErr = fmt.Errorf("%w: projector %T is shared by multiple slots; shared projectors are not quantized", errs.ErrUnsupportedOperation, p)
			return
		}
		if _, done := prepared[p]; done {
			return
		}
		linear, ok := p.(*nn.Linear)
		if !ok {
			prepareErr = fmt.Errorf("%w: projector %T is not an *nn.Linear; custom projectors are not quantized", errs.ErrUnsupportedOperation, p)
			return
		}
		quantized, err := QuantizeLinear(linear, cfg)
		if err != nil {
			prepareErr = err
			return
		}
		prepared[p] = quantized
		report.BytesBefore += linearWeightBytes(linear)
		report.BytesAfter += quantized.StorageBytes()
	}
	for _, block := range model.Blocks {
		prepare(block.Attention.Query)
		prepare(block.Attention.Key)
		prepare(block.Attention.Value)
		prepare(block.Attention.Output)
		switch ff := block.FeedForwardModule.(type) {
		case *FeedForward:
			prepare(ff.First)
			prepare(ff.Second)
		case *SwiGLU:
			prepare(ff.Gate)
			prepare(ff.Up)
			prepare(ff.Down)
		default:
			if prepareErr == nil {
				prepareErr = fmt.Errorf("%w: unsupported feed-forward module %T", errs.ErrUnsupportedOperation, block.FeedForwardModule)
			}
		}
		if prepareErr != nil {
			break
		}
	}
	if prepareErr != nil {
		for _, q := range prepared {
			_ = q.Close()
		}
		return nil, prepareErr
	}
	if model.Head != nil {
		if model.Head.Tied() {
			report.SkippedTiedLMHead = true
		} else {
			report.SkippedLMHead = true
		}
	}

	swap := func(parent *nn.ModuleBase, old Projector) error {
		replacement := prepared[old]
		if err := parent.ReplaceModule(old.(nn.Module), replacement); err != nil {
			return err
		}
		swappedIn[replacement] = true
		report.ReplacedProjectors++
		if linear, ok := old.(*nn.Linear); ok {
			_ = linear.Close()
		}
		return nil
	}
	for _, block := range model.Blocks {
		attnBase := block.Attention.ModuleBase
		if err := swap(attnBase, block.Attention.Query); err != nil {
			return nil, err
		}
		block.Attention.Query = prepared[block.Attention.Query]
		if err := swap(attnBase, block.Attention.Key); err != nil {
			return nil, err
		}
		block.Attention.Key = prepared[block.Attention.Key]
		if err := swap(attnBase, block.Attention.Value); err != nil {
			return nil, err
		}
		block.Attention.Value = prepared[block.Attention.Value]
		if err := swap(attnBase, block.Attention.Output); err != nil {
			return nil, err
		}
		block.Attention.Output = prepared[block.Attention.Output]
		switch ff := block.FeedForwardModule.(type) {
		case *FeedForward:
			if err := swap(ff.ModuleBase, ff.First); err != nil {
				return nil, err
			}
			ff.First = prepared[ff.First]
			if err := swap(ff.ModuleBase, ff.Second); err != nil {
				return nil, err
			}
			ff.Second = prepared[ff.Second]
		case *SwiGLU:
			if err := swap(ff.ModuleBase, ff.Gate); err != nil {
				return nil, err
			}
			ff.Gate = prepared[ff.Gate]
			if err := swap(ff.ModuleBase, ff.Up); err != nil {
				return nil, err
			}
			ff.Up = prepared[ff.Up]
			if err := swap(ff.ModuleBase, ff.Down); err != nil {
				return nil, err
			}
			ff.Down = prepared[ff.Down]
		}
	}
	return report, nil
}
