package training

// MetadataEntry adalah satu pasang kunci-nilai metadata checkpoint.
type MetadataEntry struct {
	Name  string
	Value string
}

// WithMetadata menambahkan entri metadata ke checkpoint dan mengembalikan
// checkpoint itu sendiri untuk pengaitan (chaining).
func (c *Checkpoint) WithMetadata(name, value string) *Checkpoint {
	if c.Metadata == nil {
		c.Metadata = make(map[string]string)
	}
	c.Metadata[name] = value
	return c
}

// CheckpointOption adalah opsi opsi untuk konfigurasi checkpoint.
type CheckpointOption func(*Checkpoint) error

// CheckpointManifest adalah ringkasan kompatibilitas satu checkpoint:
// versi format, progres, komponen yang direkam, status perlindungan
// integritas, dan identitas terdistribusi bila ada. Manifest dimaksudkan
// untuk pencatatan dan gerbang resume, bukan sebagai pengganti payload.
type CheckpointManifest struct {
	// Version adalah versi format checkpoint.
	Version uint32 `json:"version"`
	// Epoch dan Step adalah progres saat checkpoint disimpan.
	Epoch int64 `json:"epoch"`
	Step  int64 `json:"step"`
	// LearningRate adalah learning rate saat checkpoint disimpan.
	LearningRate float64 `json:"learning_rate"`
	// RNGSeed dan RNGDrawCount merekam titik aliran RNG.
	RNGSeed      int64 `json:"rng_seed"`
	RNGDrawCount int64 `json:"rng_draw_count"`
	// HasModelState melaporkan apakah model state ada.
	HasModelState bool `json:"has_model_state"`
	// HasOptimizerState melaporkan apakah optimizer state ada.
	HasOptimizerState bool `json:"has_optimizer_state"`
	// HasSchedulerState melaporkan apakah state scheduler penuh ada.
	HasSchedulerState bool `json:"has_scheduler_state"`
	// HasSamplerState melaporkan apakah state sampler direkam.
	HasSamplerState bool `json:"has_sampler_state"`
	// HasAdapterState melaporkan apakah state adapter LoRA direkam (v4+).
	HasAdapterState bool `json:"has_adapter_state,omitempty"`
	// IntegrityProtected melaporkan apakah format membawa checksum.
	IntegrityProtected bool `json:"integrity_protected"`
	// RunID, Rank, dan WorldSize adalah identitas terdistribusi bila ada.
	RunID     string `json:"run_id,omitempty"`
	Rank      uint32 `json:"rank"`
	WorldSize uint32 `json:"world_size"`
	// Metadata adalah metadata yang disimpan pada checkpoint.
	Metadata map[string]string `json:"metadata,omitempty"`
}

// Manifest mengembalikan ringkasan kompatibilitas checkpoint. Receiver nil
// menghasilkan manifest kosong.
func (c *Checkpoint) Manifest() CheckpointManifest {
	if c == nil {
		return CheckpointManifest{}
	}
	version := c.Version
	if version == 0 {
		version = checkpointVersion
	}
	return CheckpointManifest{
		Version:            version,
		Epoch:              c.Epoch,
		Step:               c.Step,
		LearningRate:       c.LearningRate,
		RNGSeed:            c.RNGSeed,
		RNGDrawCount:       c.RNGDrawCount,
		HasModelState:      c.Model != nil,
		HasOptimizerState:  len(c.Optimizer) > 0,
		HasSchedulerState:  len(c.SchedulerState) > 0,
		HasSamplerState:    len(c.SamplerState) > 0,
		HasAdapterState:    len(c.AdapterState) > 0,
		IntegrityProtected: version >= 3,
		RunID:              c.RunID,
		Rank:               c.Rank,
		WorldSize:          c.WorldSize,
		Metadata:           c.Metadata,
	}
}

// WithSchedulerState memasang state scheduler terenkode (salinan) dan
// mengembalikan checkpoint untuk pengaitan.
func (c *Checkpoint) WithSchedulerState(state []byte) *Checkpoint {
	if c == nil {
		return nil
	}
	c.SchedulerState = append([]byte(nil), state...)
	return c
}

// WithSamplerState memasang state sampler terenkode (salinan) dan
// mengembalikan checkpoint untuk pengaitan.
func (c *Checkpoint) WithSamplerState(state []byte) *Checkpoint {
	if c == nil {
		return nil
	}
	c.SamplerState = append([]byte(nil), state...)
	return c
}

// WithAdapterState memasang state adapter LoRA terenkode (salinan)
// dan mengembalikan checkpoint untuk pengaitan.
func (c *Checkpoint) WithAdapterState(state []byte) *Checkpoint {
	if c == nil {
		return nil
	}
	c.AdapterState = append([]byte(nil), state...)
	return c
}

// WithDistributedIdentity memasang identitas run terdistribusi dan
// mengembalikan checkpoint untuk pengaitan. Konsistensi rank/world
// diperiksa oleh Validate dan MarshalBinary.
func (c *Checkpoint) WithDistributedIdentity(runID string, rank, worldSize uint32) *Checkpoint {
	if c == nil {
		return nil
	}
	c.RunID = runID
	c.Rank = rank
	c.WorldSize = worldSize
	return c
}
