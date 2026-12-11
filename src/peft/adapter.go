package peft

import (
	"fmt"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

const mergedStateKey = "__merged"

// Adapter mengumpulkan beberapa LoRALinear dan mengelola state serta merge-nya.
type Adapter struct {
	*nn.ModuleBase
	mu       sync.RWMutex
	wrappers []*LoRALinear
}

// NewAdapter membuat wadah adapter dengan nama yang divalidasi.
func NewAdapter(name string) (*Adapter, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	return &Adapter{ModuleBase: base}, nil
}

// WrapLinear membungkus base dengan LoRA dan mendaftarkannya pada adapter.
func (a *Adapter) WrapLinear(name string, base Projector, config LoRAConfig) (*LoRALinear, error) {
	if a == nil || a.ModuleBase == nil {
		return nil, errs.ErrInvalidArgument
	}
	wrapper, err := NewLoRALinear(name, base, config)
	if err != nil {
		return nil, err
	}
	if err := a.ModuleBase.RegisterModule(wrapper); err != nil {
		_ = wrapper.Close()
		return nil, err
	}
	a.mu.Lock()
	a.wrappers = append(a.wrappers, wrapper)
	a.mu.Unlock()
	return wrapper, nil
}

// Wrappers mengembalikan salinan daftar adapter dalam urutan nama.
func (a *Adapter) Wrappers() []*LoRALinear {
	if a == nil {
		return nil
	}
	a.mu.RLock()
	result := append([]*LoRALinear(nil), a.wrappers...)
	a.mu.RUnlock()
	sort.Slice(result, func(i, j int) bool { return result[i].Name() < result[j].Name() })
	return result
}

// IsEnabled melaporkan apakah semua wrapper aktif. Adapter kosong
// (tanpa wrapper) melaporkan true secara vakum; pemanggil yang
// bergantung pada keberadaan wrapper memeriksa Wrappers sendiri.
func (a *Adapter) IsEnabled() bool {
	if a == nil {
		return false
	}
	for _, wrapper := range a.Wrappers() {
		if !wrapper.IsEnabled() {
			return false
		}
	}
	return true
}

// SetEnabled mengaktifkan atau menonaktifkan semua wrapper adapter.
// Saat nonaktif semua wrapper berperilaku base-only di Forward tanpa
// mengubah flag merged maupun bobot base.
func (a *Adapter) SetEnabled(enabled bool) error {
	if a == nil || a.ModuleBase == nil {
		return errs.ErrInvalidArgument
	}
	for _, wrapper := range a.Wrappers() {
		if err := wrapper.SetEnabled(enabled); err != nil {
			return err
		}
	}
	return nil
}

// Merge menyatukan semua adapter. Jika satu gagal, yang sudah menyatu dikembalikan.
func (a *Adapter) Merge() error {
	return a.setMerged(true)
}

// Unmerge memisahkan semua adapter. Jika satu gagal, yang sudah dipisah disatukan kembali.
func (a *Adapter) Unmerge() error {
	return a.setMerged(false)
}

func (a *Adapter) setMerged(target bool) error {
	wrappers := a.Wrappers()
	completed := make([]*LoRALinear, 0, len(wrappers))
	for _, wrapper := range wrappers {
		if target {
			err := wrapper.Merge()
			if err != nil {
				a.rollback(completed, false)
				return err
			}
		} else {
			err := wrapper.Unmerge()
			if err != nil {
				a.rollback(completed, true)
				return err
			}
		}
		completed = append(completed, wrapper)
	}
	return nil
}

func (a *Adapter) rollback(completed []*LoRALinear, merge bool) {
	for index := len(completed) - 1; index >= 0; index-- {
		if merge {
			_ = completed[index].Merge()
		} else {
			_ = completed[index].Unmerge()
		}
	}
}

// MarshalState menyandikan parameter adapter dan status merge.
func (a *Adapter) MarshalState() ([]byte, error) {
	if a == nil || a.ModuleBase == nil {
		return nil, errs.ErrInvalidArgument
	}
	state, err := nn.StateDictOf(a)
	if err != nil {
		return nil, err
	}
	defer state.Close()
	wrappers := a.Wrappers()
	merged := int64(0)
	if len(wrappers) > 0 {
		merged = 1
		for _, wrapper := range wrappers[1:] {
			if wrapper.IsMerged() != wrappers[0].IsMerged() {
				// Format satu flag tidak dapat mewakili state merge
				// campuran antar-wrapper; menolak lebih baik daripada
				// silently salah mewakili wrapper lainnya.
				return nil, fmt.Errorf("%w: adapter wrappers have inconsistent merged state", errs.ErrInvalidState)
			}
		}
		if !wrappers[0].IsMerged() {
			merged = 0
		}
	}
	flag, err := tensor.NewTensor(dtype.Int64)
	if err != nil {
		return nil, err
	}
	if err := tensor.Write(flag, []int64{merged}); err != nil {
		_ = flag.Close()
		return nil, err
	}
	err = state.Put(mergedStateKey, flag)
	_ = flag.Close()
	if err != nil {
		return nil, err
	}
	return state.MarshalBinary()
}

// LoadState memulihkan parameter adapter dan status merge tanpa menyentuh base.
func (a *Adapter) LoadState(data []byte) error {
	if a == nil || a.ModuleBase == nil {
		return errs.ErrInvalidArgument
	}
	decoded := nn.NewStateDict()
	defer decoded.Close()
	if err := decoded.UnmarshalBinary(data); err != nil {
		return err
	}
	flag, err := decoded.Get(mergedStateKey)
	if err != nil {
		return fmt.Errorf("%w: missing adapter merge flag", err)
	}
	values, err := tensor.Read[int64](flag)
	_ = flag.Close()
	if err != nil || len(values) != 1 || (values[0] != 0 && values[0] != 1) {
		return fmt.Errorf("%w: invalid adapter merge flag", errs.ErrInvalidSerialization)
	}
	filtered := nn.NewStateDict()
	defer filtered.Close()
	for _, name := range decoded.Names() {
		if name == mergedStateKey {
			continue
		}
		value, err := decoded.Get(name)
		if err != nil {
			return err
		}
		err = filtered.Put(name, value)
		_ = value.Close()
		if err != nil {
			return err
		}
	}
	// Himpunan nama payload harus sama persis dengan parameter adapter
	// hidup (bug-hunt F2): LoadStateDict hanya mengiterasi entri yang
	// ada, sehingga payload subset tanpa pemeriksaan ini akan
	// mempertahankan parameter basi — dan bila flag merge=1, delta
	// basi itu ikut terlipat ke bobot base pada Fase 3. Ditolak di
	// sini, sebelum mutasi Fase 1 apa pun.
	liveNames := make(map[string]bool)
	for _, named := range a.Parameters() {
		liveNames[named.Name] = true
	}
	if len(filtered.Names()) != len(liveNames) {
		return fmt.Errorf("%w: adapter payload memiliki %d tensor, adapter hidup %d", errs.ErrInvalidArgument, len(filtered.Names()), len(liveNames))
	}
	for _, name := range filtered.Names() {
		if !liveNames[name] {
			return fmt.Errorf("%w: adapter payload berisi tensor asing %q", errs.ErrInvalidArgument, name)
		}
	}
	// Pravalidasi mergeability semua wrapper SEBELUM mutasi apa pun:
	// bila payload menuntut keadaan merged, setiap wrapper wajib dapat
	// di-merge sekarang (base LinearLike dengan bobot terakses, bentuk
	// cocok, A/B hidup). Tanpa ini, kegagalan merge di Fase 3 terjadi
	// setelah parameter A/B lama sudah tertimpa payload.
	if values[0] == 1 {
		for _, wrapper := range a.Wrappers() {
			linear, ok := wrapper.Base.(LinearLike)
			if !ok || linear.WeightParameter() == nil {
				return fmt.Errorf("%w: LoRA merge requires a linear base with weight access", errs.ErrUnsupportedOperation)
			}
			weightValue := linear.WeightParameter().Value()
			if weightValue == nil {
				return errs.ErrInvalidState
			}
			metadata, err := weightValue.Metadata()
			if err != nil {
				return err
			}
			dims := metadata.Shape().Dims()
			if len(dims) != 2 || dims[0] != wrapper.OutputDim() || dims[1] != wrapper.InputDim() {
				return errs.ErrGradientShapeMismatch
			}
			if wrapper.A.Value() == nil || wrapper.B.Value() == nil {
				return errs.ErrInvalidState
			}
		}
	}

	// Rekonsiliasi state merge secara nyata terhadap base target:
	// mengeset flag saja (perilaku lama) membuat Forward melewati
	// jalur LoRA pada base yang belum pernah menerima delta (atau
	// menghitung delta dua kali), karena delta tidak pernah benar-
	// benar ditambahkan/dikurangi dari bobot base.
	//
	// Fase 1: unmerge semua wrapper yang sedang merged agar delta
	// LAMA terlepas dari base sebelum parameter LoRA ditimpa.
	wrappers := a.Wrappers()
	wasMerged := make(map[*LoRALinear]bool, len(wrappers))
	unmerged := make([]*LoRALinear, 0, len(wrappers))
	for _, wrapper := range wrappers {
		if wrapper.IsMerged() {
			wasMerged[wrapper] = true
			if err := wrapper.Unmerge(); err != nil {
				for index := len(unmerged) - 1; index >= 0; index-- {
					_ = unmerged[index].Merge()
				}
				return err
			}
			unmerged = append(unmerged, wrapper)
		}
	}
	// Fase 2: timpa parameter LoRA.
	if err := nn.LoadStateDict(a, filtered); err != nil {
		for index := len(unmerged) - 1; index >= 0; index-- {
			_ = unmerged[index].Merge()
		}
		return err
	}
	// Fase 3: terapkan state merge dari snapshot secara nyata.
	if values[0] == 1 {
		mergedNow := make([]*LoRALinear, 0, len(wrappers))
		for _, wrapper := range wrappers {
			if err := wrapper.Merge(); err != nil {
				for index := len(mergedNow) - 1; index >= 0; index-- {
					_ = mergedNow[index].Unmerge()
				}
				// Pulihkan juga status merge wrapper yang semula merged
				// (Fase 1 melepasnya) dan belum sempat di-merge ulang.
				for _, original := range wrappers {
					if !wasMerged[original] {
						continue
					}
					already := false
					for _, done := range mergedNow {
						if done == original {
							already = true
							break
						}
					}
					if !already {
						_ = original.Merge()
					}
				}
				return err
			}
			mergedNow = append(mergedNow, wrapper)
		}
	}
	return nil
}
