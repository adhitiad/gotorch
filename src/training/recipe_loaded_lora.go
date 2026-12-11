package training

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// mergedAdapterStateKey adalah kunci flag merge pada payload
// peft.Adapter.MarshalState. Nilai ini adalah kontrak format
// bersama dengan paket peft (mergedStateKey di src/peft/adapter.go);
// perubahan di sana wajib mengubah keduanya.
const mergedAdapterStateKey = "__merged"

// NewLoadedModelRecipeWithAdapter membentuk resep SFT LoRA dari model
// yang sudah diinjeksi adapter (InjectLoRAIntoDecoderOnly) dan
// tokenizer/loader yang sama dengan NewLoadedModelRecipe.
//
// Invarian yang diverifikasi sebelum recipe diterbitkan:
//   - seluruh parameter pohon model beku (tidak ada yang
//     RequiresGrad) — pelatihan penuh bukan jalur ini;
//   - adapter memiliki minimal satu wrapper, semua wrapper aktif
//     (enabled), tidak merged, dan parameter A/B semuanya trainable.
//
// Ownership: model, tokenizer, dan adapter bersifat borrowed —
// recipe tidak pernah menutup salah satunya. Pemanggil wajib
// menjaga ketiganya tetap hidup dan tidak mengubah status
// merge/enabled adapter, tidak meng-uninject, dan tidak menutup
// adapter selama recipe masih dipakai; pelanggaran adalah
// kesalahan pemakaian, bukan keadaan yang dideteksi recipe pada
// setiap step. Train memanggil model.Train(true) pada pohon model
// saja; mode adapter tidak diubah recipe (forward LoRA tidak
// bercabang pada mode train/eval).
func NewLoadedModelRecipeWithAdapter(
	cfg RecipeConfig,
	model *transformer.DecoderOnlyModel,
	adapter *peft.Adapter,
	tokenizer data.Tokenizer,
	loader *data.DataLoader,
	sampler data.StatefulSampler,
	identity LoadedModelIdentity,
	callback Callback,
) (*LoadedModelRecipe, error) {
	recipe, err := NewLoadedModelRecipe(cfg, model, tokenizer, loader, sampler, identity, callback)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*LoadedModelRecipe, error) {
		_ = recipe.Close()
		return nil, err
	}
	if adapter == nil || adapter.Name() == "" {
		return fail(fmt.Errorf("%w: LoRA recipe memerlukan adapter non-nil", errs.ErrInvalidArgument))
	}
	for _, named := range model.Parameters() {
		if named.Parameter.RequiresGrad() {
			return fail(fmt.Errorf("%w: LoRA recipe memerlukan model beku total; parameter %s masih trainable", errs.ErrInvalidArgument, named.Name))
		}
	}
	wrappers := adapter.Wrappers()
	if len(wrappers) == 0 {
		return fail(fmt.Errorf("%w: LoRA adapter tidak memiliki wrapper", errs.ErrInvalidArgument))
	}
	for _, wrapper := range wrappers {
		if !wrapper.IsEnabled() {
			return fail(fmt.Errorf("%w: LoRA wrapper %q nonaktif", errs.ErrInvalidState, wrapper.Name()))
		}
		if wrapper.IsMerged() {
			return fail(fmt.Errorf("%w: LoRA wrapper %q sudah merged", errs.ErrInvalidState, wrapper.Name()))
		}
		if wrapper.A == nil || wrapper.B == nil || !wrapper.A.RequiresGrad() || !wrapper.B.RequiresGrad() {
			return fail(fmt.Errorf("%w: parameter A/B wrapper %q harus trainable", errs.ErrInvalidArgument, wrapper.Name()))
		}
	}
	recipe.adapter = adapter
	return recipe, nil
}

// Adapter mengembalikan adapter LoRA borrowed milik recipe varian,
// atau nil pada recipe biasa.
func (r *LoadedModelRecipe) Adapter() *peft.Adapter {
	if r == nil {
		return nil
	}
	return r.adapter
}

// adapterParams mengembalikan parameter trainable adapter sebagai
// optim.Param (digunakan trainer dan state optimizer checkpoint).
func (r *LoadedModelRecipe) adapterParams() ([]optim.Param, error) {
	if r == nil || r.adapter == nil {
		return nil, fmt.Errorf("%w: recipe tidak terikat adapter", errs.ErrInvalidArgument)
	}
	trainable, err := peft.TrainableParameters(r.adapter)
	if err != nil {
		return nil, err
	}
	params := make([]optim.Param, 0, len(trainable))
	for _, named := range trainable {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}
	return params, nil
}

// checkpointParams adalah himpunan parameter pemilik state
// optimizer pada checkpoint: parameter adapter untuk recipe LoRA,
// parameter model untuk recipe biasa.
func (r *LoadedModelRecipe) checkpointParams() ([]optim.Param, error) {
	if r.adapter != nil {
		return r.adapterParams()
	}
	return optim.Parameters(r.model), nil
}

// validateAdapterStateBytes memeriksa payload state adapter terhadap
// adapter hidup TANPA mutasi apa pun: nama tensor persis sama
// (selain kunci flag merge), bentuk dan dtype setiap tensor sama,
// dan flag merge bernilai 0 (checkpoint training selalu menyimpan
// adapter yang belum merged). Dipakai Restore sebelum state apa pun
// diubah.
func validateAdapterStateBytes(adapter *peft.Adapter, data []byte) error {
	decoded := nn.NewStateDict()
	defer func() { _ = decoded.Close() }()
	if err := decoded.UnmarshalBinary(data); err != nil {
		return fmt.Errorf("%w: adapter state tidak dapat diuraikan: %v", errs.ErrInvalidArgument, err)
	}
	flag, err := decoded.Get(mergedAdapterStateKey)
	if err != nil {
		return fmt.Errorf("%w: adapter state tanpa flag merge", errs.ErrInvalidArgument)
	}
	flagValues, readErr := tensor.Read[int64](flag)
	_ = flag.Close()
	if readErr != nil || len(flagValues) != 1 || flagValues[0] != 0 {
		return fmt.Errorf("%w: adapter state checkpoint harus tidak merged", errs.ErrInvalidArgument)
	}
	live := make(map[string]*nn.Parameter)
	for _, named := range adapter.Parameters() {
		live[named.Name] = named.Parameter
	}
	names := decoded.Names()
	if len(names) != len(live)+1 {
		return fmt.Errorf("%w: adapter state memiliki %d tensor, adapter hidup %d", errs.ErrInvalidArgument, len(names)-1, len(live))
	}
	for _, name := range names {
		if name == mergedAdapterStateKey {
			continue
		}
		parameter, ok := live[name]
		if !ok {
			return fmt.Errorf("%w: adapter state berisi tensor asing %q", errs.ErrInvalidArgument, name)
		}
		value, err := decoded.Get(name)
		if err != nil {
			return err
		}
		stateMeta, err := value.Metadata()
		_ = value.Close()
		if err != nil {
			return err
		}
		liveMeta, err := parameter.Value().Metadata()
		if err != nil {
			return err
		}
		if stateMeta.DType() != liveMeta.DType() || !equalDims(stateMeta.Shape().Dims(), liveMeta.Shape().Dims()) {
			return fmt.Errorf("%w: tensor %q bentuk/dtype state (%v,%s) != adapter hidup (%v,%s)",
				errs.ErrInvalidArgument, name, stateMeta.Shape().Dims(), stateMeta.DType(), liveMeta.Shape().Dims(), liveMeta.DType())
		}
	}
	return nil
}

func equalDims(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
