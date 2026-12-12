package interop

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
)

// Dukungan multi-shard adapter SafeTensors (TASK_39 T39.1/T39.4).
// Resolusi tata letak didelegasikan penuh ke ResolveCheckpointIndex
// TASK_32: indeks adalah satu-satunya sumber kebenaran untuk tata
// letak ter-shard, himpunan nama header per shard harus sama persis
// dengan weight_map, dan kedua tata letak sekaligus ambigu. Adapter
// ini hanya memetakan hasil resolusi itu ke inspeksi kanonik TASK_38
// dan handle lazy per shard.

func (a *SafetensorsArtifactAdapter) safetensorsIndexLimits() SafetensorsIndexLimits {
	limits := DefaultSafetensorsIndexLimits()
	limits.MaxFileBytes = minArtifactInt64(limits.MaxFileBytes, a.contract.MaxManifestBytes)
	limits.MaxEntries = min(limits.MaxEntries, a.contract.MaxTensors)
	limits.MaxShardFiles = min(limits.MaxShardFiles, a.contract.MaxFiles)
	limits.MaxStringBytes = a.contract.MaxStringBytes
	return limits
}

func (a *SafetensorsArtifactAdapter) resolveSharded(ctx context.Context, dir string) (*CheckpointIndexResolution, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resolution, err := ResolveCheckpointIndex(dir, a.safetensorsIndexLimits(), a.fileLimits)
	if err != nil {
		if IsResourceLimit(err) {
			return nil, err
		}
		return nil, artifactAdapterParserError(ArtifactFormatSafetensors, 1, err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return resolution, nil
}

func (a *SafetensorsArtifactAdapter) buildShardedInspection(resolution *CheckpointIndexResolution) (ArtifactInspection, error) {
	files := append([]ArtifactFile(nil), resolution.files...)
	tensors := append([]CanonicalTensor(nil), resolution.tensors...)
	// resolution.files sudah terurut nama shard dan tensors terurut
	// nama oleh ResolveCheckpointIndex; urutkan defensif sekali lagi
	// agar kontrak manifest kanonik tidak bergantung pada detail itu.
	sort.Slice(files, func(i, j int) bool { return files[i].Name < files[j].Name })
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].Name < tensors[j].Name })
	base := filepath.Base(resolution.Directory)
	id := safetensorsInspectionID(base, resolution.TotalSizeBytes, len(tensors))
	manifest := ArtifactManifest{
		SchemaVersion: ArtifactSchemaVersion,
		ArtifactID:    id,
		Kind:          ArtifactKindStorage,
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Files:         files,
	}
	if err := manifest.Validate(a.contract); err != nil {
		return ArtifactInspection{}, err
	}
	tensorManifest := CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    id,
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Files:         files,
		Tensors:       tensors,
	}
	if err := tensorManifest.Validate(a.contract); err != nil {
		return ArtifactInspection{}, err
	}
	return ArtifactInspection{
		Detection: ArtifactDetection{
			Kind:     ArtifactKindStorage,
			Format:   ArtifactFormatSafetensors,
			Version:  1,
			Evidence: ArtifactEvidenceContent,
			Size:     resolution.TotalSizeBytes,
		},
		Manifest:       manifest,
		TensorManifest: &tensorManifest,
		Capabilities:   a.Capabilities(),
	}, nil
}

// openSharded membuka setiap berkas shard yang dirujuk resolusi.
// Ukuran diverifikasi ulang terhadap resolusi; kegagalan pada shard
// mana pun menutup semua berkas yang sudah dibuka (rollback parsial
// tidak pernah diterbitkan sebagai handle).
func (a *SafetensorsArtifactAdapter) openSharded(ctx context.Context, dir string) (ArtifactHandle, error) {
	resolution, err := a.resolveSharded(ctx, dir)
	if err != nil {
		return nil, err
	}
	inspection, err := a.buildShardedInspection(resolution)
	if err != nil {
		return nil, err
	}
	shards := make(map[string]*safetensorsShardSource, len(resolution.Shards))
	rollback := func() {
		names := make([]string, 0, len(shards))
		for name := range shards {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			_ = shards[name].file.Close()
		}
	}
	for _, shard := range resolution.Shards {
		if err := ctx.Err(); err != nil {
			rollback()
			return nil, err
		}
		if err := validateShardFileName(shard.Name); err != nil {
			rollback()
			return nil, err
		}
		// Resolusi ulang containment saat membuka: symlink yang
		// ditukar setelah ResolveCheckpointIndex tidak boleh
		// mengarahkan handle keluar direktori checkpoint.
		shardPath, err := resolveContainedFile(dir, shard.Name)
		if err != nil {
			rollback()
			return nil, err
		}
		file, err := os.Open(shardPath)
		if err != nil {
			rollback()
			return nil, artifactStatError("open safetensors shard", err)
		}
		info, err := file.Stat()
		if err != nil || info.Size() != shard.SizeBytes {
			_ = file.Close()
			rollback()
			return nil, fmt.Errorf("%w: safetensors shard %q changed size while opening", errs.ErrInvalidState, shard.Name)
		}
		shards[shard.Name] = &safetensorsShardSource{file: file, size: shard.SizeBytes}
	}
	if err := ctx.Err(); err != nil {
		rollback()
		return nil, err
	}
	locations := make(map[string]safetensorsTensorLocation, len(resolution.tensors))
	for _, canonical := range resolution.tensors {
		targetDType, ok := canonicalDTypeFromToken(canonical.DType)
		if !ok {
			rollback()
			return nil, fmt.Errorf("%w: safetensors tensor %q dtype %q", errs.ErrUnsupportedDType, canonical.Name, canonical.DType)
		}
		dims, err := shape.New(canonical.Shape...)
		if err != nil {
			rollback()
			return nil, err
		}
		locations[canonical.Name] = safetensorsTensorLocation{
			shard:  canonical.File,
			entry:  SafetensorsTensor{Name: canonical.Name, DType: targetDType, Shape: dims},
			offset: canonical.ByteOffset,
			size:   canonical.ByteSize,
		}
	}
	return &safetensorsArtifactHandle{inspection: inspection, shards: shards, tensors: locations}, nil
}
