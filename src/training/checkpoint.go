// Package training menyediakan loop pelatihan, metrik, optimizer integration,
// dan checkpoint untuk P8 (Training & Inference Runtime).
package training

import (
	"crypto/sha256"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// checkpointMagic adalah identifikasi file checkpoint GoTorch.
var checkpointMagic = [8]byte{'G', 'O', 'T', 'C', 'K', 'P', 'T', '0'}

// checkpointVersion adalah versi format checkpoint saat ini. Setiap perubahan
// yang tidak kompatibel mundur harus meningkatkan versi ini dan menambahkan
// logika migrasi di UnmarshalBinary. Versi 1 adalah layout asli (tanpa field
// RNG draw/scheduler); versi 2 menambah skalar tersebut; versi 3 menambah
// state scheduler/sampler, identitas terdistribusi, dan trailer checksum
// SHA-256; versi 4 menambah state adapter LoRA (TASK_35) setelah field
// terdistribusi dan sebelum trailer. MarshalBinary menulis layout sesuai
// Version struct (0 berarti versi saat ini), sehingga versi tidak dikenal
// tetap termarshal dan ditolak oleh UnmarshalBinary.
const checkpointVersion uint32 = 4

// minCheckpointVersion adalah versi format checkpoint terlama yang masih
// dapat dibaca.
const minCheckpointVersion uint32 = 1

// maxCheckpointEntryBytes membatasi ukuran satu entri model/optimizer
// untuk mencegah alokasi berlebihan dari file yang bermusuhan. Batas ini
// dinaikkan dari 1 GiB setelah kualifikasi SmolLM2-135M menemukan bahwa
// state optimizer float64 satu model saja melampauinya (SGD ~1,08 GB,
// Adam ~2,15 GB untuk 134,5 juta parameter); 8 GiB menampung checkpoint
// optimizer kelas model tersebut dengan cadangan, sementara model yang
// jauh lebih besar membutuhkan format streaming/chunked tersendiri.
const maxCheckpointEntryBytes = 8 << 30

// maxCheckpointMetadataBytes membatasi satu nama/nilai metadata.
// Metadata ditulis dengan prefix panjang uint32, sehingga batasnya
// jauh di bawah batas entri model/optimizer.
const maxCheckpointMetadataBytes = 1 << 20

// maxCheckpointFileBytes membatasi ukuran file checkpoint yang dibaca
// dari disk. Load memeriksa ukuran melalui Stat dan membaca melalui
// LimitReader sebelum penguraian, sehingga alokasi tetap terikat oleh
// batas ini; 32 GiB menampung file checkpoint kelas SmolLM2 (SGD
// ~1,6 GB, Adam ~2,7 GB) dengan cadangan. Desain saat ini membaca
// seluruh berkas ke memori, sehingga konsumsi puncak load sebanding
// dengan ukuran berkas ditambah salinan hasil urai.
const maxCheckpointFileBytes int64 = 32 << 30

// Batas ukuran field-format v3. State scheduler/sampler bawaan berukuran
// kecil; batas ini hanya pagar terhadap file bermusuhan.
const (
	maxSchedulerStateBytes  = 16 << 20
	maxSamplerStateBytes    = 16 << 20
	maxCheckpointRunIDBytes = 256
	// maxAdapterStateBytes membatasi state adapter LoRA pada format
	// v4. Adapter jauh lebih kecil dari bobot model penuh, tetapi
	// batas ini menyelaraskan diri dengan pagar entri umum agar
	// file bermusuhan tetap ditolak sebelum alokasi.
	maxAdapterStateBytes = 8 << 30
	// maxCheckpointRNGDrawCount membatasi fast-forward RNG saat
	// restore (bug-hunt F5): RestoreRNGState dan rng.FromState
	// mengonsumsi draw satu per satu, sehingga DrawCount dari file
	// jahat (mis. MaxInt64) akan membuat resume hang efektif.
	// 1e8 draw primitif adalah orde detik pada jalur referensi dan
	// jauh di atas konsumsi resume yang realistis.
	maxCheckpointRNGDrawCount = 100_000_000
)

// Checkpoint adalah snapshot lengkap dari status pelatihan: bobot model,
// status optimizer, status scheduler (skalar dan, pada format v3, state
// terenkode), progres pelatihan (epoch/step), learning rate, seed RNG, dan
// jumlah draw RNG untuk reproduksi state secara persis.
type Checkpoint struct {
	// Versi format checkpoint.
	Version uint32
	// Epoch pelatihan saat checkpoint disimpan (dimulai dari 1).
	Epoch int64
	// Langkah pelatihan (jumlah batch yang diproses).
	Step int64
	// Learning rate saat checkpoint disimpan.
	LearningRate float64
	// Seed RNG untuk reproduktivitas pelatihan.
	RNGSeed int64
	// RNGDrawCount adalah jumlah draw primitif RNG sejak seeding, dengan
	// semantik paket rng.Generator: setiap panggilan Uint64 dihitung satu
	// dan seluruh metode turunannya dibangun dari primitif itu, sehingga
	// fast-forward sejumlah ini mereproduksi aliran secara persis.
	RNGDrawCount int64
	// SchedulerStep adalah langkah scheduler saat checkpoint disimpan
	// (skalar kompatibilitas; state penuh ada di SchedulerState pada v3).
	SchedulerStep int64
	// SchedulerLR adalah learning rate scheduler saat checkpoint disimpan.
	SchedulerLR float64
	// Model menyimpan salinan parameter dan buffer model.
	Model *nn.StateDict
	// Optimizer menyimpan status optimizer yang di-encode (hasil MarshalState).
	Optimizer []byte
	// SchedulerState adalah state scheduler terenkode
	// (optim.StatefulScheduler.MarshalState). Kosong pada checkpoint v1/v2.
	SchedulerState []byte
	// SamplerState adalah state sampler terenkode
	// (data.StatefulSampler.MarshalState). Kosong berarti tidak direkam.
	SamplerState []byte
	// AdapterState adalah state adapter LoRA terenkode
	// (peft.Adapter.MarshalState) pada format v4. Kosong berarti
	// checkpoint bukan checkpoint training LoRA; recipe LoRA
	// menolak checkpoint tanpa field ini saat Restore.
	AdapterState []byte
	// RunID adalah identitas run terdistribusi. Kosong berarti proses tunggal.
	RunID string
	// Rank adalah rank worker dalam world. Hanya bermakna bila WorldSize > 0.
	Rank uint32
	// WorldSize adalah jumlah worker dalam world; 0 berarti proses tunggal.
	WorldSize uint32
	// Metadata adalah pasangan kunci-nilai opsional untuk catatan pelatihan.
	Metadata map[string]string
}

// NewCheckpoint membentuk Checkpoint baru dengan model yang diberikan.
func NewCheckpoint(epoch, step int64, learningRate float64, rngSeed int64, model *nn.StateDict) *Checkpoint {
	return &Checkpoint{
		Version:      checkpointVersion,
		Epoch:        epoch,
		Step:         step,
		LearningRate: learningRate,
		RNGSeed:      rngSeed,
		Model:        model,
		Metadata:     make(map[string]string),
	}
}

// MarshalBinary menyandikan checkpoint menjadi format biner yang stabil
// sesuai Version struct (0 berarti format saat ini, checkpointVersion):
//
//	magic(8) + version(4) + epoch(8) + step(8) + learningRate(8) + rngSeed(8)
//	+ [v2+] rngDrawCount(8) + schedulerStep(8) + schedulerLR(8)
//	+ metadataCount(4) + metadata entries
//	+ modelLen(8) + model + optimizerLen(8) + optimizer
//	+ [v3+] schedulerStateLen(8) + schedulerState
//	+ [v3+] samplerStateLen(8) + samplerState
//	+ [v3+] runIDLen(4) + runID + rank(4) + worldSize(4)
//	+ [v4+] adapterStateLen(8) + adapterState
//	+ [v3+] sha256(seluruh byte sebelumnya)
//
// Field v3 ditulis untuk semua versi >= 3 dan field adapter untuk
// semua versi >= 4; menulis versi lama secara eksplisit
// mempertahankan kompatibilitas fixture lama. Versi yang lebih baru
// dari yang didukung tetap termarshal agar dapat ditolak pembaca.
func (c *Checkpoint) MarshalBinary() ([]byte, error) {
	if c == nil {
		return nil, errs.ErrInvalidArgument
	}
	if c.Model == nil {
		return nil, fmt.Errorf("%w: model state is required", errs.ErrInvalidArgument)
	}
	// LR tak hingga/NaN tidak pernah valid untuk resume (bug-hunt
	// F4); tolak saat tulis agar tidak menghasilkan file yang
	// perilakunya bergantung pada jalur restore yang dipilih.
	if math.IsNaN(c.LearningRate) || math.IsInf(c.LearningRate, 0) ||
		math.IsNaN(c.SchedulerLR) || math.IsInf(c.SchedulerLR, 0) {
		return nil, fmt.Errorf("%w: checkpoint learning rate harus finite", errs.ErrInvalidArgument)
	}

	version := c.Version
	if version == 0 {
		version = checkpointVersion
	}
	// Field v3 (state scheduler/sampler, identitas terdistribusi,
	// trailer checksum) ditulis untuk semua versi >= 3, bukan hanya
	// versi saat ini, agar fixture v3 eksplisit tetap termarshal
	// persis seperti sebelumnya. Field adapter hanya untuk >= 4.
	hasV3 := version >= 3

	modelBytes, err := c.Model.MarshalBinary()
	if err != nil {
		return nil, err
	}
	if len(modelBytes) > maxCheckpointEntryBytes {
		return nil, errs.ErrShapeOverflow
	}
	if uint64(len(c.Optimizer)) > uint64(maxCheckpointEntryBytes) {
		return nil, errs.ErrShapeOverflow
	}
	if hasV3 {
		if uint64(len(c.SchedulerState)) > maxSchedulerStateBytes ||
			uint64(len(c.SamplerState)) > maxSamplerStateBytes ||
			uint64(len(c.RunID)) > maxCheckpointRunIDBytes {
			return nil, errs.ErrShapeOverflow
		}
	}
	if version >= 4 && uint64(len(c.AdapterState)) > maxAdapterStateBytes {
		return nil, errs.ErrShapeOverflow
	}

	metadata := c.Metadata
	if metadata == nil {
		metadata = make(map[string]string)
	}
	names := make([]string, 0, len(metadata))
	for name := range metadata {
		names = append(names, name)
	}
	sortStrings(names)

	buffer := make([]byte, 0, 256)
	buffer = append(buffer, checkpointMagic[:]...)
	buffer = appendUint32(buffer, version)
	buffer = appendInt64(buffer, c.Epoch)
	buffer = appendInt64(buffer, c.Step)
	buffer = appendFloat64(buffer, c.LearningRate)
	buffer = appendInt64(buffer, c.RNGSeed)
	if version >= 2 {
		buffer = appendInt64(buffer, c.RNGDrawCount)
		buffer = appendInt64(buffer, c.SchedulerStep)
		buffer = appendFloat64(buffer, c.SchedulerLR)
	}

	buffer = appendUint32(buffer, uint32(len(names)))
	for _, name := range names {
		value := metadata[name]
		// Kunci/nilai kosong tidak dapat dibaca kembali
		// (decodeString menolak panjang 0; bug-hunt F3) — tolak
		// saat tulis, bukan menulis file yang tidak termuat.
		if len(name) == 0 || len(value) == 0 {
			return nil, fmt.Errorf("%w: checkpoint metadata name/value tidak boleh kosong", errs.ErrInvalidArgument)
		}
		if uint64(len(name)) > uint64(maxCheckpointMetadataBytes) || uint64(len(value)) > uint64(maxCheckpointMetadataBytes) {
			return nil, errs.ErrShapeOverflow
		}
		buffer = appendUint32(buffer, uint32(len(name)))
		buffer = append(buffer, name...)
		buffer = appendUint32(buffer, uint32(len(value)))
		buffer = append(buffer, value...)
	}

	buffer = appendUint64(buffer, uint64(len(modelBytes)))
	buffer = append(buffer, modelBytes...)

	buffer = appendUint64(buffer, uint64(len(c.Optimizer)))
	buffer = append(buffer, c.Optimizer...)

	if hasV3 {
		buffer = appendUint64(buffer, uint64(len(c.SchedulerState)))
		buffer = append(buffer, c.SchedulerState...)
		buffer = appendUint64(buffer, uint64(len(c.SamplerState)))
		buffer = append(buffer, c.SamplerState...)
		buffer = appendUint32(buffer, uint32(len(c.RunID)))
		buffer = append(buffer, c.RunID...)
		buffer = appendUint32(buffer, c.Rank)
		buffer = appendUint32(buffer, c.WorldSize)
		if version >= 4 {
			buffer = appendUint64(buffer, uint64(len(c.AdapterState)))
			buffer = append(buffer, c.AdapterState...)
		}
		checksum := sha256.Sum256(buffer)
		buffer = append(buffer, checksum[:]...)
	}

	if uint64(len(buffer)) > uint64(maxCheckpointFileBytes) {
		return nil, errs.ErrShapeOverflow
	}
	return buffer, nil
}
