package interop

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/transformer"
)

// LoadModelBundle memuat bundle yang ditulis ExportDecoderOnlyModel:
// manifest divalidasi, config dan generation metadata diurai ulang,
// bobot dimuat ketat melalui jalur BuildAndLoadDecoderOnlyModel, dan bila
// bundle memuat adapter, injeksi LoRA diterapkan dengan opsi yang sama
// seperti saat ekspor sebelum state adapter dimuat. injectOpts wajib
// non-nil bila bundle berisi adapter.
func LoadModelBundle(ctx context.Context, dir string, injectOpts *peft.InjectLoRAOptions) (*transformer.DecoderOnlyModel, *peft.Adapter, *ModelLoadManifest, error) {
	if ctx == nil {
		return nil, nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	manifest, plan, err := ReadModelBundlePlan(dir)
	if err != nil {
		return nil, nil, nil, err
	}
	// Bangun indeks nama-ke-shard dari header shard saja. Payload dibaca
	// sekali oleh loader ketat setelah indeks lengkap; membaca berkas penuh
	// di sini akan menggandakan I/O bobot.
	weightMap := map[string]string{}
	for _, shard := range manifest.WeightShards {
		if err := validateShardFileName(shard); err != nil {
			return nil, nil, nil, err
		}
		if err := CheckWeightSourceSupported(shard); err != nil {
			return nil, nil, nil, err
		}
		names, rerr := ReadSafetensorsNames(filepath.Join(dir, shard), DefaultSafetensorsLimits())
		if rerr != nil {
			return nil, nil, nil, fmt.Errorf("read shard %q header: %w", shard, rerr)
		}
		for _, name := range names {
			weightMap[name] = shard
		}
	}
	indexJSON, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		return nil, nil, nil, err
	}
	index, err := ParseSafetensorsIndex(indexJSON, DefaultSafetensorsIndexLimits())
	if err != nil {
		return nil, nil, nil, err
	}
	targetDType, err := parseManifestDType(manifest.LoadDType)
	if err != nil {
		return nil, nil, nil, err
	}
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir, index, ModelBuildOptions{DType: targetDType})
	if err != nil {
		return nil, nil, nil, err
	}
	fail := func(err error) (*transformer.DecoderOnlyModel, *peft.Adapter, *ModelLoadManifest, error) {
		_ = model.Close()
		return nil, nil, nil, err
	}
	if manifest.Adapter == nil {
		return model, nil, manifest, nil
	}
	if injectOpts == nil {
		return fail(fmt.Errorf("%w: bundle contains an adapter but no injection options were given", errs.ErrInvalidArgument))
	}
	adapter, err := peft.NewAdapter(manifest.Adapter.RootName)
	if err != nil {
		return fail(err)
	}
	failAdapter := func(err error) (*transformer.DecoderOnlyModel, *peft.Adapter, *ModelLoadManifest, error) {
		_ = adapter.Close()
		return fail(err)
	}
	if _, err := peft.InjectLoRAIntoDecoderOnly(model, adapter, *injectOpts); err != nil {
		return failAdapter(err)
	}
	adapterData, err := readBoundedFile(filepath.Join(dir, manifest.Adapter.File), 64<<20)
	if err != nil {
		return failAdapter(err)
	}
	if err := adapter.LoadState(adapterData); err != nil {
		return failAdapter(err)
	}
	return model, adapter, manifest, nil
}
