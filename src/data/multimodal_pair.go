package data

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Modality adalah jenis media pada sampel multimodal.
type Modality string

const (
	ModalityText  Modality = "text"
	ModalityImage Modality = "image"
	ModalityAudio Modality = "audio"
	ModalityVideo Modality = "video"
)

// IsValid melaporkan apakah modality dikenal.
func (m Modality) IsValid() bool {
	switch m {
	case ModalityText, ModalityImage, ModalityAudio, ModalityVideo:
		return true
	default:
		return false
	}
}

// PairSample menggabungkan sampel dasar (biasanya teks) dengan sampel
// media menjadi satu sampel multimodal: field dasar dipertahankan apa
// adanya, field media diberi prefix "<modality>_" kecuali yang sudah
// berprefix tersebut, field "modality" dicatat, dan metadata alignment
// yang dikenal (timestamp_ms, start_time_seconds, duration_seconds,
// sample_rate) disalin sebagai "media_<key>". Bila kedua sampel membawa
// sample_id yang berbeda, pairing ditolak agar pasangan yang tidak
// sepadan tidak pernah terbentuk.
func PairSample(base Sample, media Sample, modality Modality) (Sample, error) {
	if !modality.IsValid() {
		return Sample{}, fmt.Errorf("%w: unknown modality %q", errs.ErrInvalidArgument, modality)
	}
	if modality == ModalityText {
		return Sample{}, fmt.Errorf("%w: media modality must not be text", errs.ErrInvalidArgument)
	}
	baseID, hasBaseID := SampleID(base)
	mediaID, hasMediaID := SampleID(media)
	if hasBaseID && hasMediaID && baseID != mediaID {
		return Sample{}, fmt.Errorf("%w: sample_id mismatch base=%q media=%q", errs.ErrInvalidArgument, baseID, mediaID)
	}
	prefix := string(modality) + "_"
	fields := make(map[string]any, len(base.Names())+len(media.Names())+2)
	for _, name := range base.Names() {
		value, _ := base.Value(name)
		fields[name] = value
	}
	for _, name := range media.Names() {
		value, _ := media.Value(name)
		paired := name
		if len(name) < len(prefix) || name[:len(prefix)] != prefix {
			paired = prefix + name
		}
		if _, exists := fields[paired]; exists {
			return Sample{}, fmt.Errorf("%w: paired field %q collides with base field", errs.ErrInvalidArgument, paired)
		}
		fields[paired] = value
	}
	fields["modality"] = string(modality)
	for _, key := range []string{"timestamp_ms", "start_time_seconds", "duration_seconds", "sample_rate"} {
		if value, ok := media.Value(key); ok {
			fields["media_"+key] = value
		}
	}
	return NewSample(fields)
}
