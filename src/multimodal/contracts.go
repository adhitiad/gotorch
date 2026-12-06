// Package multimodal menyediakan kontrak modalitas, proyeksi ke ruang
// bersama, blok fusi cross-attention, dan workflow skor lintas modalitas
// untuk GoTorch. Klaim dukungan di paket ini terbatas pada jalur yang
// teruji oleh fixture end-to-end (citra dari bytes terdekode, audio dari
// WAV PCM, dan frame video yang sudah terekstrak menjadi tensor);
// kontainer video (MP4 dsb.) tidak didekode di sini.
package multimodal

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Nilai modalitas yang dikenal kontrak ini.
const (
	ModalityText  = "text"
	ModalityImage = "image"
	ModalityAudio = "audio"
	ModalityVideo = "video"
)

// IsModality melaporkan apakah nilai adalah modalitas yang dikenal.
func IsModality(m string) bool {
	switch m {
	case ModalityText, ModalityImage, ModalityAudio, ModalityVideo:
		return true
	default:
		return false
	}
}

// Timestamp adalah rentang waktu satu unit sequence (frame audio/video).
type Timestamp struct {
	Start time.Duration
	End   time.Duration
}

// Validate memeriksa timestamp: durasi non-negatif dan end >= start.
func (t Timestamp) Validate() error {
	if t.Start < 0 || t.End < t.Start {
		return fmt.Errorf("%w: invalid timestamp [%v,%v]", errs.ErrInvalidArgument, t.Start, t.End)
	}
	return nil
}

// ModalitySequence adalah deskripsi tervalidasi satu sequence fitur
// modalitas beserta metadata momennya.
type ModalitySequence struct {
	Modality     string
	Features     *tensor.Tensor
	Timestamps   []Timestamp // boleh kosong untuk citra/teks
	SampleRateHz int64       // wajib >0 untuk audio/video bila Timestamps terisi
}

// Validate memeriksa modalitas dikenal, fitur tidak nil, dan metadata
// timestamp konsisten dengan fitur (jumlah timestamp sama dengan jumlah
// frame pada dimensi sequence yang didokumentasikan pemanggil melalui
// SequenceLength).
func (s ModalitySequence) Validate(sequenceLength int64) error {
	if !IsModality(s.Modality) {
		return fmt.Errorf("%w: unknown modality %q", errs.ErrInvalidArgument, s.Modality)
	}
	if s.Features == nil {
		return fmt.Errorf("%w: modality %s sequence has nil features", errs.ErrInvalidArgument, s.Modality)
	}
	if len(s.Timestamps) > 0 {
		if int64(len(s.Timestamps)) != sequenceLength {
			return fmt.Errorf("%w: %d timestamps for sequence length %d", errs.ErrInvalidArgument, len(s.Timestamps), sequenceLength)
		}
		if s.SampleRateHz <= 0 {
			return fmt.Errorf("%w: modality %s with timestamps needs positive sample rate", errs.ErrInvalidArgument, s.Modality)
		}
		for _, ts := range s.Timestamps {
			if err := ts.Validate(); err != nil {
				return err
			}
		}
	}
	return nil
}

// VideoInfo mendeskripsikan video sumber sebelum sampling frame.
type VideoInfo struct {
	FPS        float64
	FrameCount int64
	Width      int64
	Height     int64
}
