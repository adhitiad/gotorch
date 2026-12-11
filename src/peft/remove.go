package peft

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// RemoveLoRAFromDecoderOnly melepaskan wrapper LoRA milik adapter
// dari model dan mengembalikan setiap slot proyektor ke *nn.Linear
// asalnya. Semantik terminal dan transaksional:
//
//   - Validasi penuh (kepemilikan setiap wrapper, kelengkapan
//     injeksi, basis berupa *nn.Linear) dilakukan sebelum swap
//     pertama; kegagalan meninggalkan model persis seperti semula.
//   - Remove TIDAK menutup wrapper dan TIDAK mengubah bobot base
//     maupun status beku parameter base (param beku tetap beku;
//     pemanggil boleh Unfreeze sendiri). Bila adapter dalam keadaan
//     merged saat pelepasan, delta yang sudah terlipat ke bobot base
//     tetap di sana — pelepasan tidak melakukan unmerge diam-diam;
//     pemanggil yang ingin bobot base asli harus Unmerge lebih dulu.
//   - Setelah pelepasan, daftar wrapper internal adapter dikosongkan
//     dan adapter bersifat terminal: jangan injeksikan adapter yang
//     sama lagi (submodul lamanya masih terdaftar di pohon adapter).
//     Tutup adapter lewat Close dan buat Adapter baru untuk siklus
//     injeksi berikutnya. Panggilan kedua terhadap model yang sama
//     ditolak.
//   - Kepemilikan: model dan adapter tetap milik pemanggil;
//     fungsi ini hanya menukar field proyektor model.
func RemoveLoRAFromDecoderOnly(model *transformer.DecoderOnlyModel, adapter *Adapter) error {
	if model == nil || model.ModuleBase == nil {
		return fmt.Errorf("%w: nil decoder-only model", errs.ErrInvalidArgument)
	}
	if adapter == nil || adapter.ModuleBase == nil {
		return fmt.Errorf("%w: nil adapter", errs.ErrInvalidArgument)
	}
	wrappers := adapter.Wrappers()
	if len(wrappers) == 0 {
		return fmt.Errorf("%w: adapter tidak memiliki wrapper untuk dilepas", errs.ErrInvalidArgument)
	}
	owned := make(map[*LoRALinear]bool, len(wrappers))
	for _, wrapper := range wrappers {
		owned[wrapper] = true
	}

	type planned struct {
		slot   injectSlot
		linear *nn.Linear
	}
	var plans []planned
	found := make(map[*LoRALinear]bool, len(wrappers))
	for index, block := range model.Blocks {
		slots, err := blockInjectSlots(block, index)
		if err != nil {
			return err
		}
		for _, slot := range slots {
			wrapper, ok := slot.get().(*LoRALinear)
			if !ok {
				continue
			}
			if !owned[wrapper] {
				return fmt.Errorf("%w: projector %s dibungkus LoRA dari adapter lain", errs.ErrInvalidArgument, slot.logical)
			}
			linear, ok := wrapper.Base.(*nn.Linear)
			if !ok || linear == nil {
				return fmt.Errorf("%w: projector %s base bukan *nn.Linear; tidak dapat dilepas", errs.ErrUnsupportedOperation, slot.logical)
			}
			if found[wrapper] {
				return fmt.Errorf("%w: wrapper %s muncul pada dua slot", errs.ErrInvalidState, slot.logical)
			}
			found[wrapper] = true
			plans = append(plans, planned{slot: slot, linear: linear})
		}
	}
	if len(plans) == 0 {
		return fmt.Errorf("%w: adapter tidak terinjeksi pada model ini", errs.ErrInvalidArgument)
	}
	if len(found) != len(wrappers) {
		return fmt.Errorf("%w: adapter hanya sebagian terinjeksi pada model (%d dari %d wrapper ditemukan)", errs.ErrInvalidState, len(found), len(wrappers))
	}

	// Fase swap: semua validasi sudah lolos dan set tidak dapat gagal.
	for _, plan := range plans {
		plan.slot.set(plan.linear)
	}
	adapter.mu.Lock()
	adapter.wrappers = nil
	adapter.mu.Unlock()
	return nil
}
