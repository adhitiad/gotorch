package interop

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/transformer"
)

// ModelBuildOptions mengontrol konstruksi dan pemuatan satu model
// decoder-only dari checkpoint Safetensors.
type ModelBuildOptions struct {
	// DType adalah dtype target model. Invalid berarti Float32; hanya
	// Float32/Float64 yang diterima (modul nn/transformer). Tensor sumber
	// float16/bfloat16/float64 dikonversi secara eksplisit ke dtype ini.
	DType dtype.DType
	// TieWeights bila non-nil memaksa mode tied/untied. Nil berarti:
	// nilai tie_word_embeddings dari config bila dinyatakan, selain itu
	// tied tepat bila checkpoint tidak memuat lm_head.weight.
	TieWeights *bool
	// DescriptorID memilih deskriptor arsitektur; kosong berarti
	// "decoder-only" bawaan.
	DescriptorID string
	// LoadMode adalah kebijakan kelengkapan kunci checkpoint. Nilai
	// kosong berarti strict. Permissive hanya mengabaikan tensor ekstra
	// yang tidak dikenal; parameter yang hilang tidak pernah
	// diinisialisasi diam-diam (lihat CheckpointLoadMode).
	LoadMode CheckpointLoadMode
	// LoadLimits membatasi pemuatan shard oleh loader ketat. Struct
	// nol berarti DefaultSafetensorsLoadLimits.
	LoadLimits SafetensorsLoadLimits
	// IndexLimits dan FileLimits hanya dipakai oleh
	// BuildAndLoadDecoderOnlyModelFromDirectory saat me-resolve layout
	// berkas. Struct nol berarti default masing-masing.
	IndexLimits SafetensorsIndexLimits
	FileLimits  SafetensorsLimits
	// MaxMaterializedBytes membatasi estimasi payload checkpoint yang
	// dimaterialisasi pada entry point FromDirectory (byte sumber
	// tensor + byte hasil konversi dtype). Nol berarti memakai
	// LoadLimits.MaxTotalBytes yang efektif. Nilai negatif ditolak.
	// Batas ini tidak termasuk kerangka parameter model yang dialokasikan
	// builder sebelum pemuatan.
	MaxMaterializedBytes int64
	// MemoryBudget, bila tidak nil, dipakai sebagai gerbang admission
	// kategori heap: builder mereservasi estimasi kerangka model dan
	// entry FromDirectory mereservasi estimasi materialisasi payload.
	// Reservasi dilepas saat muat selesai (termasuk gagal); budget ini
	// mencatat puncak selama muat, bukan retensi model setelahnya.
	MemoryBudget *memory.Budget
	// CollectLoadMetrics mengaktifkan pengukuran fase muat pada
	// ModelLoadReport.Metrics. Nonaktif secara default.
	CollectLoadMetrics bool
	// PackedQuantizedWeights, bila true, mengikat LM head (harus untied)
	// sebagai modul packed inference-only dari bobot GPTQ/AWQ/EXL2 alih-alih
	// proyektor dense. Default false: fallback dekuantisasi eksplisit tetap
	// dipakai. Varian di luar subset tetap ditolak dequantizer/packer.
	PackedQuantizedWeights bool
}

func (o ModelBuildOptions) normalizedLoadLimits() SafetensorsLoadLimits {
	if o.LoadLimits == (SafetensorsLoadLimits{}) {
		return DefaultSafetensorsLoadLimits()
	}
	return o.LoadLimits
}

func (o ModelBuildOptions) normalizedIndexLimits() SafetensorsIndexLimits {
	if o.IndexLimits == (SafetensorsIndexLimits{}) {
		return DefaultSafetensorsIndexLimits()
	}
	return o.IndexLimits
}

func (o ModelBuildOptions) normalizedFileLimits() SafetensorsLimits {
	if o.FileLimits == (SafetensorsLimits{}) {
		return DefaultSafetensorsLimits()
	}
	return o.FileLimits
}

// ModelLoadReport merangkum hasil pemuatan bobot yang berhasil.
type ModelLoadReport struct {
	Architecture      string         `json:"architecture"`
	DescriptorID      string         `json:"descriptor_id"`
	DescriptorVersion int            `json:"descriptor_version"`
	TiedWeights       bool           `json:"tied_weights"`
	LoadedKeys        int            `json:"loaded_keys"`
	ConvertedKeys     int            `json:"converted_keys"`
	TargetDType       string         `json:"target_dtype"`
	SourceDTypes      map[string]int `json:"source_dtypes"`
	// Field berikut ditambahkan di akhir struct demi kompatibilitas
	// literal posisional pemakai lama.
	LoadMode string                 `json:"load_mode"`
	Metrics  *CheckpointLoadMetrics `json:"metrics,omitempty"`
}

// CheckWeightSourceSupported menolak format bobot di luar Safetensors.
// .pt/.pth/.bin/.pkl dan format tak dikenal ditolak eksplisit; tidak ada
// jalur konversi pickle/arbitrary-object yang diterima.
func CheckWeightSourceSupported(name string) error {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".safetensors":
		return nil
	case ".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt":
		return fmt.Errorf("%w: weight format %q is not supported; safetensors only", errs.ErrUnsupportedOperation, filepath.Ext(name))
	default:
		return fmt.Errorf("%w: unknown weight format for %q; safetensors only", errs.ErrUnsupportedOperation, name)
	}
}

func hfNormToComponent(norm HuggingFaceNorm) string {
	switch norm {
	case HuggingFaceNormRMS:
		return transformer.ComponentNormRMS
	case HuggingFaceNormLayer:
		return transformer.ComponentNormLayer
	default:
		return string(norm)
	}
}
