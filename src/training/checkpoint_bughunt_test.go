package training

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/optim"
)

// TestCheckpointMarshalRejectsEmptyMetadata mempin bug-hunt F3:
// metadata dengan nilai (atau kunci) kosong harus ditolak saat
// marshal — sebelumnya file tersimpan tetapi tidak pernah bisa
// dimuat kembali (decodeString menolak panjang 0).
func TestCheckpointMarshalRejectsEmptyMetadata(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	for name, mutate := range map[string]func(*Checkpoint){
		"nilai kosong":    func(c *Checkpoint) { c.WithMetadata("note", "") },
		"kunci kosong":    func(c *Checkpoint) { c.WithMetadata("", "v") },
		"metadata normal": func(c *Checkpoint) { c.WithMetadata("note", "x") },
	} {
		cp := NewCheckpoint(1, 1, 0.01, 1, model)
		mutate(cp)
		_, err := cp.MarshalBinary()
		if name == "metadata normal" {
			if err != nil {
				t.Fatalf("%s: marshal valid ditolak: %v", name, err)
			}
			continue
		}
		if !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: %v, want ErrInvalidArgument", name, err)
		}
	}
}

// TestDecodeStringRejectsOverlongMetadata mempin sisi decode F3:
// cap 1 MiB per entri metadata juga ditegakkan saat membaca, bukan
// hanya saat menulis.
func TestDecodeStringRejectsOverlongMetadata(t *testing.T) {
	length := uint32(maxCheckpointMetadataBytes + 1)
	buf := make([]byte, 4+int(length))
	binary.LittleEndian.PutUint32(buf, length)
	if _, _, err := decodeString(buf, 0); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("panjang berlebih: %v, want ErrInvalidSerialization", err)
	}
}

// TestCheckpointValidateRejectsNonFiniteLearningRate mempin bug-hunt
// F4: NaN lolos perbandingan <= 0 dan > 0 klasik; LR harus positif
// dan finite, SchedulerLR harus finite.
func TestCheckpointValidateRejectsNonFiniteLearningRate(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	for name, mutate := range map[string]func(*Checkpoint){
		"LR NaN":          func(c *Checkpoint) { c.LearningRate = math.NaN() },
		"LR Inf":          func(c *Checkpoint) { c.LearningRate = math.Inf(1) },
		"SchedulerLR NaN": func(c *Checkpoint) { c.SchedulerLR = math.NaN() },
		"SchedulerLR Inf": func(c *Checkpoint) { c.SchedulerLR = math.Inf(-1) },
	} {
		cp := NewCheckpoint(1, 1, 0.01, 1, model)
		mutate(cp)
		if err := cp.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("%s: Validate=%v, want ErrInvalidArgument", name, err)
		}
	}
	ok := NewCheckpoint(1, 1, 0.01, 1, model)
	if err := ok.Validate(); err != nil {
		t.Fatalf("checkpoint valid ditolak: %v", err)
	}
}

// TestRestoreAllRejectsNaNLearningRate mempin sisi RestoreAll F4:
// jalur Load+RestoreAll tanpa Validate tidak boleh diam-diam
// melewatkan penetapan LR untuk nilai NaN.
func TestRestoreAllRejectsNaNLearningRate(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	params := optim.Parameters(module)
	opt, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	defer opt.Close()
	optBytes, err := opt.MarshalState(params)
	if err != nil {
		t.Fatal(err)
	}
	cp := NewCheckpoint(1, 1, math.NaN(), 1, model)
	cp.Optimizer = optBytes
	result := &ResumeResult{Checkpoint: cp}
	if err := result.RestoreAll(module, opt, params, nil, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("RestoreAll LR NaN: %v, want ErrInvalidArgument", err)
	}
	if opt.LearningRate() != 0.05 {
		t.Fatalf("LR optimizer berubah menjadi %v pada restore yang ditolak", opt.LearningRate())
	}
}

// TestCheckpointValidateRejectsExcessiveRNGDraws mempin bug-hunt F5.
func TestCheckpointValidateRejectsExcessiveRNGDraws(t *testing.T) {
	module := newTestCheckpointModule(t)
	model, err := modelState(module)
	if err != nil {
		t.Fatalf("StateDictOf: %v", err)
	}
	cp := NewCheckpoint(1, 1, 0.01, 1, model)
	cp.RNGDrawCount = maxCheckpointRNGDrawCount + 1
	if err := cp.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("draw berlebih: %v, want ErrInvalidArgument", err)
	}
	cp.RNGDrawCount = maxCheckpointRNGDrawCount
	if err := cp.Validate(); err != nil {
		t.Fatalf("draw pada batas harus diterima: %v", err)
	}
}
