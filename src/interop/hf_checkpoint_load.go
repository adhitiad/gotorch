package interop

import (
	"context"
	"fmt"
	"runtime"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/transformer"
)

func canonicalTokenToDType(token string) (dtype.DType, bool) {
	for _, value := range []dtype.DType{
		dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
		dtype.Complex64, dtype.Complex128,
	} {
		if value.String() == token {
			return value, true
		}
	}
	return dtype.Invalid, false
}

// checkpointMaterializedEstimate menghitung byte payload checkpoint
// yang akan dimaterialisasi builder: byte sumber setiap tensor (yang
// dimuat loader ke StateDict sumber) ditambah byte hasil konversinya
// ke dtype target bila konversi diizinkan. Tensor yang konversinya
// tidak diizinkan dihitung hanya byte sumbernya; builder akan menolak
// tensor wajib seperti itu pada saat konversi.
func checkpointMaterializedEstimate(tensors []CanonicalTensor, target dtype.DType) (int64, error) {
	var total int64
	for _, tensor := range tensors {
		next, err := checkedArtifactAdd(total, tensor.ByteSize)
		if err != nil {
			return 0, err
		}
		total = next
		convertedBytes := tensor.ByteSize
		if source, known := canonicalTokenToDType(tensor.DType); known && CheckpointDTypeConversionAllowed(source, target) {
			numel, err := canonicalArtifactCheckedNumel(tensor.Shape)
			if err != nil {
				return 0, fmt.Errorf("canonical tensor %q: %w", tensor.Name, err)
			}
			targetSize, err := target.Size()
			if err != nil {
				return 0, err
			}
			if numel > 0 && targetSize > maxSafetensorsInt64/numel {
				return 0, fmt.Errorf("%w: canonical tensor %q materialized size overflows", errs.ErrShapeOverflow, tensor.Name)
			}
			convertedBytes = numel * targetSize
		}
		next, err = checkedArtifactAdd(total, convertedBytes)
		if err != nil {
			return 0, err
		}
		total = next
	}
	return total, nil
}

func validateCheckpointLimitConsistency(fileLimits SafetensorsLimits, loadLimits SafetensorsLoadLimits) error {
	if fileLimits.MaxFileBytes > loadLimits.MaxShardFileBytes ||
		fileLimits.MaxHeaderBytes > loadLimits.MaxHeaderBytes ||
		fileLimits.MaxTensors > loadLimits.MaxTensors ||
		fileLimits.MaxShapeRank > loadLimits.MaxShapeRank ||
		fileLimits.MaxElements > loadLimits.MaxElements ||
		fileLimits.MaxStringBytes > loadLimits.MaxStringBytes {
		return fmt.Errorf("%w: safetensors file limits must not exceed checkpoint load limits", errs.ErrInvalidArgument)
	}
	return nil
}

// BuildAndLoadDecoderOnlyModelFromDirectory adalah entry point T32.2:
// ia me-resolve layout checkpoint di dir (single-file
// model.safetensors maupun sharded via safetensors.index.json),
// menjalankan preflight budget materialisasi, lalu mendelegasikan ke
// BuildAndLoadDecoderOnlyModel yang sudah ada dengan indeks hasil
// resolusi. Tidak ada parser kedua: header dibaca oleh pembaca header
// bersama dan payload oleh ReadSafetensorsFile/loader yang ada.
//
// Batas yang berlaku adalah gabungan konsistennya: batas indeks saat
// resolusi, batas berkas/header saat membaca header dan shard, batas
// muat loader (termasuk total byte berkas shard), dan budget
// materialisasi (opts.MaxMaterializedBytes, atau LoadLimits.
// MaxTotalBytes bila nol) untuk estimasi byte sumber+konversi.
// Kegagalan setelah resolusi mengembalikan resolution untuk diagnosis
// dengan model dan report nil; kegagalan tidak pernah menerbitkan
// model parsial. Tensor hasil muat adalah salinan yang dimiliki model,
// sehingga berkas sumber boleh ditutup atau dihapus setelah build.
func BuildAndLoadDecoderOnlyModelFromDirectory(ctx context.Context, plan *HuggingFacePlan, dir string, opts ModelBuildOptions) (*transformer.DecoderOnlyModel, *ModelLoadReport, *CheckpointIndexResolution, error) {
	if ctx == nil {
		return nil, nil, nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if plan == nil {
		return nil, nil, nil, fmt.Errorf("%w: plan is required", errs.ErrInvalidArgument)
	}
	if opts.MaxMaterializedBytes < 0 {
		return nil, nil, nil, fmt.Errorf("%w: max materialized bytes must not be negative", errs.ErrInvalidArgument)
	}
	indexLimits := opts.normalizedIndexLimits()
	fileLimits := opts.normalizedFileLimits()
	loadLimits := opts.normalizedLoadLimits()
	if err := indexLimits.Validate(); err != nil {
		return nil, nil, nil, err
	}
	if err := fileLimits.Validate(); err != nil {
		return nil, nil, nil, err
	}
	if err := loadLimits.Validate(); err != nil {
		return nil, nil, nil, err
	}
	if err := validateCheckpointLimitConsistency(fileLimits, loadLimits); err != nil {
		return nil, nil, nil, err
	}
	var indexStartedAt time.Time
	var indexStartMem runtime.MemStats
	if opts.CollectLoadMetrics {
		indexStartedAt = time.Now()
		runtime.ReadMemStats(&indexStartMem)
	}
	resolution, err := ResolveCheckpointIndex(dir, indexLimits, fileLimits)
	if err != nil {
		return nil, nil, nil, err
	}
	var indexMetric *CheckpointLoadPhaseMetric
	if opts.CollectLoadMetrics {
		metric := checkpointPhaseMetric(CheckpointPhaseIndexParse, indexStartedAt, indexStartMem)
		indexMetric = &metric
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, resolution, err
	}
	targetDType := opts.DType
	if targetDType == dtype.Invalid {
		targetDType = dtype.Float32
	}
	var materializedEstimate int64
	if targetDType == dtype.Float32 || targetDType == dtype.Float64 {
		estimate, err := checkpointMaterializedEstimate(resolution.tensors, targetDType)
		if err != nil {
			return nil, nil, resolution, err
		}
		materializedEstimate = estimate
		budget := opts.MaxMaterializedBytes
		if budget == 0 {
			budget = loadLimits.MaxTotalBytes
		}
		if estimate > budget {
			return nil, nil, resolution, &ResourceLimitError{Limit: "checkpoint_materialized_bytes", Actual: estimate, Allowed: budget}
		}
	}
	if opts.MemoryBudget != nil && materializedEstimate > 0 {
		reservation, err := reserveCheckpointMemory(ctx, opts.MemoryBudget, materializedEstimate, "checkpoint materialization")
		if err != nil {
			return nil, nil, resolution, err
		}
		defer releaseCheckpointReservation(reservation)
	}
	model, report, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir, resolution.Index, opts)
	if err != nil {
		return nil, nil, resolution, err
	}
	if indexMetric != nil {
		if report.Metrics == nil {
			report.Metrics = &CheckpointLoadMetrics{}
		}
		report.Metrics.Phases = append([]CheckpointLoadPhaseMetric{*indexMetric}, report.Metrics.Phases...)
	}
	return model, report, resolution, nil
}

func checkedCheckpointMul(a int64, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("%w: negative checkpoint size term", errs.ErrInvalidArgument)
	}
	if a > 0 && b > maxSafetensorsInt64/a {
		return 0, fmt.Errorf("%w: checkpoint size term overflows", errs.ErrShapeOverflow)
	}
	return a * b, nil
}

// checkpointSkeletonBytes mengestimasi byte heap kerangka parameter
// model (parameter sesuai arsitektur dan tied mode, plus buffer tabel
// RoPE pada dtype target) dari dimensi plan. Estimasi ini adalah
// gerbang admission budget, bukan pengukuran alokasi.
func checkpointSkeletonBytes(plan *HuggingFacePlan, target dtype.DType, tied bool, attentionBias bool) (int64, error) {
	vocab := int64(plan.VocabularySize)
	hidden := int64(plan.ModelDim)
	intermediate := int64(plan.HiddenDim)
	layers := int64(plan.Layers)
	heads := int64(plan.QueryHeads)
	kvHeads := int64(plan.KeyValueHeads)
	maxPosition := int64(plan.MaxPositionEmbeddings)
	if vocab <= 0 || hidden <= 0 || intermediate <= 0 || layers <= 0 || heads <= 0 || kvHeads <= 0 || maxPosition <= 0 {
		return 0, fmt.Errorf("%w: checkpoint plan dimensions must be positive", errs.ErrInvalidArgument)
	}
	headDim := int64(plan.HeadDim)
	if headDim <= 0 {
		if hidden%heads != 0 {
			return 0, fmt.Errorf("%w: checkpoint plan hidden size must be divisible by query heads", errs.ErrInvalidArgument)
		}
		headDim = hidden / heads
	}
	kvDim, err := checkedCheckpointMul(kvHeads, headDim)
	if err != nil {
		return 0, err
	}
	perLayerTerms := [][2]int64{
		{hidden, hidden},
		{kvDim, hidden},
		{kvDim, hidden},
		{hidden, hidden},
		{2, hidden},
		{intermediate, hidden},
		{intermediate, hidden},
		{hidden, intermediate},
	}
	var perLayer int64
	for _, term := range perLayerTerms {
		elements, err := checkedCheckpointMul(term[0], term[1])
		if err != nil {
			return 0, err
		}
		next, err := checkedArtifactAdd(perLayer, elements)
		if err != nil {
			return 0, err
		}
		perLayer = next
	}
	var parameterCount int64
	addElements := func(elements int64) error {
		next, err := checkedArtifactAdd(parameterCount, elements)
		if err != nil {
			return err
		}
		parameterCount = next
		return nil
	}
	if elements, err := checkedCheckpointMul(vocab, hidden); err != nil {
		return 0, err
	} else if err := addElements(elements); err != nil {
		return 0, err
	}
	if err := addElements(hidden); err != nil {
		return 0, err
	}
	if !tied {
		if elements, err := checkedCheckpointMul(vocab, hidden); err != nil {
			return 0, err
		} else if err := addElements(elements); err != nil {
			return 0, err
		}
	}
	if attentionBias {
		// Bias q/k/v per layer: vektor query selebar hidden dan dua
		// vektor KV selebar kvDim.
		biasPerLayer, err := checkedCheckpointMul(hidden+2*kvDim, layers)
		if err != nil {
			return 0, err
		}
		if err := addElements(biasPerLayer); err != nil {
			return 0, err
		}
	}
	if perLayerTotal, err := checkedCheckpointMul(perLayer, layers); err != nil {
		return 0, err
	} else if err := addElements(perLayerTotal); err != nil {
		return 0, err
	}
	targetSize, err := target.Size()
	if err != nil {
		return 0, err
	}
	total, err := checkedCheckpointMul(parameterCount, targetSize)
	if err != nil {
		return 0, err
	}
	if plan.Architecture.Position == HuggingFacePositionRoPE {
		pairs := headDim / 2
		bufferElements, err := checkedCheckpointMul(2*pairs, maxPosition)
		if err != nil {
			return 0, err
		}
		bufferBytes, err := checkedCheckpointMul(bufferElements, targetSize)
		if err != nil {
			return 0, err
		}
		next, err := checkedArtifactAdd(total, bufferBytes)
		if err != nil {
			return 0, err
		}
		total = next
	}
	return total, nil
}

func reserveCheckpointMemory(ctx context.Context, budget *memory.Budget, bytes int64, what string) (*memory.Reservation, error) {
	if budget == nil || bytes <= 0 {
		return nil, nil
	}
	reservation, err := budget.Reserve(ctx, memory.MemoryHeap, bytes)
	if err != nil {
		return nil, err
	}
	if !reservation.Satisfied() {
		granted, requested := reservation.Bytes(), reservation.Requested()
		_ = reservation.Release()
		return nil, fmt.Errorf("%w: %s budget grant %d of %d bytes", memory.ErrMemoryLimit, what, granted, requested)
	}
	return reservation, nil
}

func releaseCheckpointReservation(reservation *memory.Reservation) {
	if reservation != nil {
		_ = reservation.Release()
	}
}
