package peft

import (
	"fmt"
	"math/rand"
	"path"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// InjectLoRAOptions mengontrol injeksi LoRA ke model dekoder.
type InjectLoRAOptions struct {
	// Targets adalah pola glob (path.Match) atas nama logis proyektor:
	// "layers.{i}.attention.{query,key,value,output}" dan
	// "layers.{i}.feed_forward.{first,second,gate,up,down}". Kosong
	// berarti default query+value attention setiap layer.
	Targets []string
	Rank    int64
	// Alpha adalah skala LoRA; 0 berarti alpha=rank (konvensi NewLoRALinear).
	Alpha float64
	DType dtype.DType
	RNG   *rand.Rand
	// KeepBaseTrainable=false (default) membekukan seluruh parameter
	// pohon model (termasuk bobot base yang dibungkus) sehingga hanya
	// parameter A/B adapter yang trainable; A/B berada di pohon Adapter,
	// bukan di pohon model. true membiarkan parameter model lain tetap
	// trainable (bobot base yang dibungkus tetap selalu dibekukan).
	KeepBaseTrainable bool
}

// InjectReport merangkum hasil injeksi LoRA.
type InjectReport struct {
	// Injected adalah kunci logis proyektor yang dibungkus, terurut
	// menurut urutan blok dan posisi proyektor dalam blok.
	Injected []string
}

// DefaultLoRATargets mengembalikan target bawaan injeksi: query dan
// value attention setiap layer.
func DefaultLoRATargets() []string {
	return []string{"layers.*.attention.query", "layers.*.attention.value"}
}

func matchTargets(key string, targets []string) (bool, error) {
	for _, pattern := range targets {
		matched, err := path.Match(pattern, key)
		if err != nil {
			return false, fmt.Errorf("%w: invalid LoRA target pattern %q", errs.ErrInvalidArgument, pattern)
		}
		if matched {
			return true, nil
		}
	}
	return false, nil
}

type injectSlot struct {
	logical string
	parent  *nn.ModuleBase
	get     func() Projector
	set     func(Projector)
}

// InjectLoRAIntoDecoderOnly membungkus proyektor Linear terpilih pada
// model dekoder dengan LoRALinear yang terdaftar pada adapter. Injeksi
// bersifat atomik pada fase persiapan: kegagalan saat menyiapkan wrapper
// apa pun meninggalkan model tidak berubah. Bobot base dari proyektor
// yang dibungkus selalu dibekukan; dengan KeepBaseTrainable=false
// seluruh pohon model dibekukan sehingga hanya A/B adapter yang
// trainable. Proyektor non-Linear (termasuk yang terkuantisasi) ditolak
// eksplisit oleh jalur ini.
func InjectLoRAIntoDecoderOnly(model *transformer.DecoderOnlyModel, adapter *Adapter, opts InjectLoRAOptions) (*InjectReport, error) {
	if model == nil || model.ModuleBase == nil {
		return nil, fmt.Errorf("%w: nil decoder-only model", errs.ErrInvalidArgument)
	}
	if adapter == nil || adapter.ModuleBase == nil {
		return nil, fmt.Errorf("%w: nil adapter", errs.ErrInvalidArgument)
	}
	if opts.Rank <= 0 {
		return nil, fmt.Errorf("%w: LoRA rank must be positive, got %d", errs.ErrInvalidArgument, opts.Rank)
	}
	if opts.Alpha < 0 {
		return nil, fmt.Errorf("%w: LoRA alpha must not be negative, got %v", errs.ErrInvalidArgument, opts.Alpha)
	}
	targets := opts.Targets
	if len(targets) == 0 {
		targets = DefaultLoRATargets()
	}
	for _, pattern := range targets {
		if _, err := path.Match(pattern, ""); err != nil {
			return nil, fmt.Errorf("%w: invalid LoRA target pattern %q", errs.ErrInvalidArgument, pattern)
		}
	}
	rng := opts.RNG
	if rng == nil {
		rng = nn.NewRNG(1)
	}
	loraConfig := LoRAConfig{Rank: opts.Rank, Alpha: opts.Alpha, DType: opts.DType, RNG: rng}

	// Kumpulkan slot proyektor dengan kunci logisnya.
	type planned struct {
		slot    injectSlot
		linear  *nn.Linear
		wrapper *LoRALinear
	}
	var plans []planned
	// failPlans menutup semua wrapper yang sudah disiapkan sebelum fase
	// swap; dipakai setiap jalur error pada fase preparasi agar tidak ada
	// wrapper yang bocor dan model tetap utuh.
	failPlans := func(err error) (*InjectReport, error) {
		for _, p := range plans {
			_ = p.wrapper.Close()
		}
		return nil, err
	}
	seenWrapperNames := make(map[string]bool)
	report := &InjectReport{}
	for index, block := range model.Blocks {
		slots := []injectSlot{}
		attnBase := block.Attention.ModuleBase
		slots = append(slots,
			injectSlot{logical: fmt.Sprintf("layers.%d.attention.query", index), parent: attnBase,
				get: func() Projector { return block.Attention.Query }, set: func(p Projector) { block.Attention.Query = p }},
			injectSlot{logical: fmt.Sprintf("layers.%d.attention.key", index), parent: attnBase,
				get: func() Projector { return block.Attention.Key }, set: func(p Projector) { block.Attention.Key = p }},
			injectSlot{logical: fmt.Sprintf("layers.%d.attention.value", index), parent: attnBase,
				get: func() Projector { return block.Attention.Value }, set: func(p Projector) { block.Attention.Value = p }},
			injectSlot{logical: fmt.Sprintf("layers.%d.attention.output", index), parent: attnBase,
				get: func() Projector { return block.Attention.Output }, set: func(p Projector) { block.Attention.Output = p }},
		)
		switch ff := block.FeedForwardModule.(type) {
		case *transformer.FeedForward:
			slots = append(slots,
				injectSlot{logical: fmt.Sprintf("layers.%d.feed_forward.first", index), parent: ff.ModuleBase,
					get: func() Projector { return ff.First }, set: func(p Projector) { ff.First = p }},
				injectSlot{logical: fmt.Sprintf("layers.%d.feed_forward.second", index), parent: ff.ModuleBase,
					get: func() Projector { return ff.Second }, set: func(p Projector) { ff.Second = p }},
			)
		case *transformer.SwiGLU:
			slots = append(slots,
				injectSlot{logical: fmt.Sprintf("layers.%d.feed_forward.gate", index), parent: ff.ModuleBase,
					get: func() Projector { return ff.Gate }, set: func(p Projector) { ff.Gate = p }},
				injectSlot{logical: fmt.Sprintf("layers.%d.feed_forward.up", index), parent: ff.ModuleBase,
					get: func() Projector { return ff.Up }, set: func(p Projector) { ff.Up = p }},
				injectSlot{logical: fmt.Sprintf("layers.%d.feed_forward.down", index), parent: ff.ModuleBase,
					get: func() Projector { return ff.Down }, set: func(p Projector) { ff.Down = p }},
			)
		default:
			return failPlans(fmt.Errorf("%w: block %d feed-forward module %T is not supported for LoRA injection", errs.ErrUnsupportedOperation, index, block.FeedForwardModule))
		}
		for _, slot := range slots {
			matched, err := matchTargets(slot.logical, targets)
			if err != nil {
				return failPlans(err)
			}
			if !matched {
				continue
			}
			linear, ok := slot.get().(*nn.Linear)
			if !ok || linear == nil {
				return failPlans(fmt.Errorf("%w: projector %s is %T, not *nn.Linear", errs.ErrUnsupportedOperation, slot.logical, slot.get()))
			}
			// Nama wrapper harus unik dalam submodule layer adapter;
			// duplikat (mis. proyektor yang sama dipakai dua slot) akan
			// gagal di tengah fase swap dan meninggalkan injeksi parsial,
			// jadi ditolak di sini saat model masih utuh.
			wrapperKey := fmt.Sprintf("%d/%s", index, linear.Name())
			if seenWrapperNames[wrapperKey] {
				return failPlans(fmt.Errorf("%w: duplicate LoRA wrapper name %q in layer %d for projector %s", errs.ErrUnsupportedOperation, linear.Name(), index, slot.logical))
			}
			seenWrapperNames[wrapperKey] = true
			wrapper, err := NewLoRALinear(linear.Name(), linear, loraConfig)
			if err != nil {
				return failPlans(fmt.Errorf("inject %s: %w", slot.logical, err))
			}
			plans = append(plans, planned{slot: slot, linear: linear, wrapper: wrapper})
			report.Injected = append(report.Injected, slot.logical)
		}
	}
	if len(plans) == 0 {
		return nil, fmt.Errorf("%w: no projector matched LoRA targets %v", errs.ErrInvalidArgument, targets)
	}
	// Adapter yang sudah memiliki wrapper pada layer yang dibutuhkan tidak
	// dapat menerima submodule "layerN" kedua; deteksi dari nama parameter
	// terqualifikasi penuh sebelum fase swap menyentuh model.
	neededLayers := make(map[int]bool)
	for _, plan := range plans {
		var blockIndex int
		if _, err := fmt.Sscanf(plan.slot.logical, "layers.%d.", &blockIndex); err != nil {
			return failPlans(err)
		}
		neededLayers[blockIndex] = true
	}
	for _, named := range adapter.Parameters() {
		for layer := range neededLayers {
			if strings.HasPrefix(named.Name, fmt.Sprintf("layer%d.", layer)) {
				return failPlans(fmt.Errorf("%w: adapter already contains wrappers for layer %d (parameter %q)", errs.ErrUnsupportedOperation, layer, named.Name))
			}
		}
	}

	// Fase swap. Freeze setelah swap hanya boleh gagal pada parameter
	// yang sudah ditutup (SetRequiresGrad menolak parameter closed).
	// Periksa di fase persiapan agar kegagalan itu tidak meninggalkan
	// model setengah tertukar; setelah preflight ini Freeze(model)
	// tidak punya jalur error yang tersisa.
	if !opts.KeepBaseTrainable {
		for _, named := range model.Parameters() {
			if named.Parameter.Value() == nil {
				return failPlans(fmt.Errorf("%w: model parameter %q is closed; cannot freeze it after injection", errs.ErrInvalidState, named.Name))
			}
		}
	}
	// Fase swap: daftarkan wrapper pada submodul adapter per-layer, lalu
	// tukar field proyektor. Wrapper tidak diregistrasi ulang pada pohon
	// model (base Linear tetap anak pohon model, sehingga StateDict model
	// tetap memuat bobot base; A/B hidup di pohon Adapter).
	subByLayer := make(map[int]*nn.ModuleBase)
	for _, plan := range plans {
		var blockIndex int
		if _, err := fmt.Sscanf(plan.slot.logical, "layers.%d.", &blockIndex); err != nil {
			return nil, err
		}
		sub, ok := subByLayer[blockIndex]
		if !ok {
			var err error
			sub, err = nn.NewModule(fmt.Sprintf("layer%d", blockIndex))
			if err != nil {
				return nil, err
			}
			if err := adapter.RegisterModule(sub); err != nil {
				_ = sub.Close()
				return nil, err
			}
			subByLayer[blockIndex] = sub
		}
		if err := sub.RegisterModule(plan.wrapper); err != nil {
			return nil, err
		}
		adapter.mu.Lock()
		adapter.wrappers = append(adapter.wrappers, plan.wrapper)
		adapter.mu.Unlock()
		plan.slot.set(plan.wrapper)
		if plan.linear.Weight != nil {
			_ = plan.linear.Weight.SetRequiresGrad(false)
		}
		if plan.linear.Bias != nil {
			_ = plan.linear.Bias.SetRequiresGrad(false)
		}
	}
	if !opts.KeepBaseTrainable {
		if err := Freeze(model); err != nil {
			return nil, err
		}
	}
	return report, nil
}
