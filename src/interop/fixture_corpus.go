package interop

import (
	"fmt"
	"path"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// FixtureCorpusSchemaVersion adalah versi skema korpus fixture
// interoperability TASK_43 T43.1. Korpus ini adalah daftar berkas
// terpin yang boleh dipakai sebagai bahan bukti matriks T43.0; record
// di sini tidak pernah menaikkan level dukungan dengan sendirinya.
const FixtureCorpusSchemaVersion = 1

const (
	fixtureCorpusCommittedPrefix = "src/interop/testdata/"
	fixtureCorpusMaxFiles        = 64
	fixtureCorpusMaxFileBytes    = int64(1) << 40
	fixtureCorpusMaxNotesBytes   = 2048
	fixtureCorpusUpdateEnv       = "GOTORCH_UPDATE_FIXTURE_CORPUS"
)

// FixtureKind menyatakan maksud sebuah fixture. Fixture valid harus
// diterima; kind negatif menandai berkas yang sengaja ditolak dan wajib
// menjelaskan perilaku yang diuji lewat Notes.
type FixtureKind string

const (
	FixtureKindValid       FixtureKind = "valid"
	FixtureKindMalformed   FixtureKind = "malformed"
	FixtureKindAdversarial FixtureKind = "adversarial"
	FixtureKindTruncated   FixtureKind = "truncated"
	FixtureKindOversized   FixtureKind = "oversized"
	FixtureKindAmbiguous   FixtureKind = "ambiguous"
	FixtureKindUnsupported FixtureKind = "unsupported"
)

// Validate memeriksa kind fixture.
func (k FixtureKind) Validate() error {
	switch k {
	case FixtureKindValid, FixtureKindMalformed, FixtureKindAdversarial,
		FixtureKindTruncated, FixtureKindOversized, FixtureKindAmbiguous,
		FixtureKindUnsupported:
		return nil
	default:
		return fmt.Errorf("%w: fixture kind %q is not valid/malformed/adversarial/truncated/oversized/ambiguous/unsupported", errs.ErrInvalidArgument, string(k))
	}
}

// FixtureAvailability membedakan fixture kecil yang masuk CI dari
// fixture besar yang hanya boleh diunduh di luar repo.
type FixtureAvailability string

const (
	// FixtureCommitted berarti byte fixture tinggal di bawah
	// src/interop/testdata dan selalu tersedia bagi CI.
	FixtureCommitted FixtureAvailability = "committed"
	// FixtureDownload berarti byte fixture tidak pernah di-vendor;
	// SourceURL dan digest menjadi satu-satunya pin.
	FixtureDownload FixtureAvailability = "download"
)

// Validate memeriksa availability fixture.
func (a FixtureAvailability) Validate() error {
	switch a {
	case FixtureCommitted, FixtureDownload:
		return nil
	default:
		return fmt.Errorf("%w: fixture availability %q is not committed/download", errs.ErrInvalidArgument, string(a))
	}
}

// FixtureExpectation menyatakan hasil yang harus diamati test integritas
// korpus untuk sebuah fixture CI. Fixture unduhan memakai not-run karena
// byte-nya tidak ada di repo.
type FixtureExpectation string

const (
	FixtureExpectedAccepted        FixtureExpectation = "accepted"
	FixtureExpectedRejectedInspect FixtureExpectation = "rejected-inspect"
	FixtureExpectedRejectedOpen    FixtureExpectation = "rejected-open"
	FixtureExpectedNotRun          FixtureExpectation = "not-run"
)

// Validate memeriksa ekspektasi fixture.
func (e FixtureExpectation) Validate() error {
	switch e {
	case FixtureExpectedAccepted, FixtureExpectedRejectedInspect,
		FixtureExpectedRejectedOpen, FixtureExpectedNotRun:
		return nil
	default:
		return fmt.Errorf("%w: fixture expectation %q is not accepted/rejected-inspect/rejected-open/not-run", errs.ErrInvalidArgument, string(e))
	}
}

// FixtureFile adalah satu berkas terpin pada korpus: path repo-relatif
// (atau nama cache untuk unduhan), ukuran, dan SHA-256 penuh.
type FixtureFile struct {
	Path      string `json:"path"`
	SizeBytes int64  `json:"size_bytes"`
	SHA256    string `json:"sha256"`
}

// FixtureRecord adalah satu fixture pada korpus T43.1. Setiap record
// mencatat format TASK_38, producer/versi, lisensi, revisi sumber
// immutable, dan ekspektasi perilaku adapter.
type FixtureRecord struct {
	ID              string              `json:"id"`
	Format          ArtifactFormatID    `json:"format"`
	Kind            FixtureKind         `json:"kind"`
	Availability    FixtureAvailability `json:"availability"`
	Expectation     FixtureExpectation  `json:"expectation"`
	Producer        string              `json:"producer"`
	ProducerVersion string              `json:"producer_version"`
	License         string              `json:"license"`
	SourceRevision  string              `json:"source_revision"`
	SourceURL       string              `json:"source_url,omitempty"`
	Notes           string              `json:"notes,omitempty"`
	// Entry adalah berkas yang diumpankan ke adapter; wajib salah satu Files.
	Entry string        `json:"entry"`
	Files []FixtureFile `json:"files"`
}

// Clone mengembalikan salinan record yang bebas alias slice.
func (r FixtureRecord) Clone() FixtureRecord {
	r.Files = append([]FixtureFile(nil), r.Files...)
	return r
}

// Validate memeriksa satu fixture: identitas format TASK_38, metadata
// provenance wajib, path aman, digest sha256, urutan berkas, dan
// konsistensi availability/expectation/kind.
func (r FixtureRecord) Validate() error {
	if err := validateFixtureID(r.ID); err != nil {
		return err
	}
	if err := r.Format.Validate(); err != nil {
		return err
	}
	if _, ok := ArtifactFormatVersionRange(r.Format); !ok {
		return fmt.Errorf("%w: fixture record format %q is not a known TASK_38 format", errs.ErrInvalidArgument, r.Format)
	}
	if err := r.Kind.Validate(); err != nil {
		return err
	}
	if err := r.Availability.Validate(); err != nil {
		return err
	}
	if err := r.Expectation.Validate(); err != nil {
		return err
	}
	for _, field := range []struct {
		name  string
		value string
		max   int
	}{
		{"producer", r.Producer, 512},
		{"producer_version", r.ProducerVersion, 512},
		{"license", r.License, 64},
	} {
		if err := validateArtifactContractString(field.value, field.max, "fixture "+field.name, false); err != nil {
			return err
		}
		if strings.TrimSpace(field.value) != field.value {
			return fmt.Errorf("%w: fixture %s has surrounding whitespace", errs.ErrInvalidArgument, field.name)
		}
	}
	if err := validateFixtureLicense(r.License); err != nil {
		return err
	}
	if err := validateFixtureSourceRevision(r.SourceRevision); err != nil {
		return err
	}
	if r.Notes != "" {
		if err := validateArtifactContractString(r.Notes, fixtureCorpusMaxNotesBytes, "fixture notes", true); err != nil {
			return err
		}
		if strings.TrimSpace(r.Notes) != r.Notes {
			return fmt.Errorf("%w: fixture notes have surrounding whitespace", errs.ErrInvalidArgument)
		}
	}
	committed := r.Availability == FixtureCommitted
	switch r.Availability {
	case FixtureCommitted:
		if r.Expectation == FixtureExpectedNotRun {
			return fmt.Errorf("%w: committed fixture %q cannot have expectation %q", errs.ErrInvalidArgument, r.ID, r.Expectation)
		}
		if r.SourceURL != "" {
			return fmt.Errorf("%w: committed fixture %q must not carry a source URL", errs.ErrInvalidArgument, r.ID)
		}
	case FixtureDownload:
		if r.Expectation != FixtureExpectedNotRun {
			return fmt.Errorf("%w: download fixture %q must use expectation %q", errs.ErrInvalidArgument, r.ID, FixtureExpectedNotRun)
		}
		if r.SourceURL == "" {
			return fmt.Errorf("%w: download fixture %q requires a source URL", errs.ErrInvalidArgument, r.ID)
		}
		provenance := ArtifactProvenance{Publisher: "fixture-corpus", SourceURL: r.SourceURL}
		if err := provenance.Validate(DefaultArtifactContractLimits()); err != nil {
			return fmt.Errorf("fixture %q source URL: %w", r.ID, err)
		}
		if r.Notes == "" {
			return fmt.Errorf("%w: download fixture %q requires notes with retrieval scope", errs.ErrInvalidArgument, r.ID)
		}
	}
	if r.Kind == FixtureKindValid {
		if committed && r.Expectation != FixtureExpectedAccepted {
			return fmt.Errorf("%w: valid fixture %q must be accepted, got %q", errs.ErrInvalidArgument, r.ID, r.Expectation)
		}
	} else {
		if r.Expectation == FixtureExpectedAccepted {
			return fmt.Errorf("%w: fixture %q is %q but expects acceptance", errs.ErrInvalidArgument, r.ID, r.Kind)
		}
		if r.Notes == "" {
			return fmt.Errorf("%w: %q fixture %q requires notes describing the rejection being exercised", errs.ErrInvalidArgument, r.Kind, r.ID)
		}
	}
	if len(r.Files) == 0 {
		return fmt.Errorf("%w: fixture %q has no files", errs.ErrInvalidArgument, r.ID)
	}
	if len(r.Files) > fixtureCorpusMaxFiles {
		return &ResourceLimitError{Limit: "fixture_corpus_files", Actual: int64(len(r.Files)), Allowed: fixtureCorpusMaxFiles}
	}
	if err := validateFixtureFilePath(r.Entry, committed); err != nil {
		return fmt.Errorf("fixture %q entry: %w", r.ID, err)
	}
	entryFound := false
	for i, file := range r.Files {
		if err := validateFixtureFilePath(file.Path, committed); err != nil {
			return err
		}
		if i > 0 && r.Files[i-1].Path >= file.Path {
			return fmt.Errorf("%w: fixture %q files must be sorted by unique path", errs.ErrInvalidArgument, r.ID)
		}
		if file.Path == r.Entry {
			entryFound = true
		}
		if file.SizeBytes <= 0 || file.SizeBytes > fixtureCorpusMaxFileBytes {
			return &ResourceLimitError{Limit: "fixture_corpus_file_bytes", Actual: file.SizeBytes, Allowed: fixtureCorpusMaxFileBytes}
		}
		if err := validateRawRequiredDigest(file.SHA256, "fixture file sha256"); err != nil {
			return fmt.Errorf("fixture %q: %w", r.ID, err)
		}
	}
	if !entryFound {
		return fmt.Errorf("%w: fixture %q entry %q is not one of its files", errs.ErrInvalidArgument, r.ID, r.Entry)
	}
	return nil
}

func validateFixtureID(id string) error {
	if err := validateArtifactContractString(id, 96, "fixture id", false); err != nil {
		return err
	}
	if strings.TrimSpace(id) != id {
		return fmt.Errorf("%w: fixture id has surrounding whitespace", errs.ErrInvalidArgument)
	}
	if path.Clean(id) != id || strings.Contains(id, "..") || strings.HasPrefix(id, "/") || strings.HasSuffix(id, "/") {
		return fmt.Errorf("%w: fixture id %q is not a clean relative identifier", errs.ErrInvalidArgument, id)
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		ok := c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-' || c == '/'
		if !ok {
			return fmt.Errorf("%w: fixture id %q must be lowercase identifier characters", errs.ErrInvalidArgument, id)
		}
	}
	if strings.Contains(id, "//") {
		return fmt.Errorf("%w: fixture id %q contains an empty segment", errs.ErrInvalidArgument, id)
	}
	return nil
}

func validateFixtureFilePath(name string, committed bool) error {
	if err := validateArtifactContractString(name, 512, "fixture file path", false); err != nil {
		return err
	}
	if strings.Contains(name, "\\") || strings.Contains(name, "://") {
		return fmt.Errorf("%w: fixture file path %q must use forward slashes and must not be a URL", errs.ErrInvalidArgument, name)
	}
	if strings.TrimSpace(name) != name || path.IsAbs(name) || path.Clean(name) != name {
		return fmt.Errorf("%w: fixture file path %q is not a clean relative path", errs.ErrInvalidArgument, name)
	}
	if name == "." || strings.HasPrefix(name, "../") || strings.Contains(name, "/../") {
		return fmt.Errorf("%w: fixture file path %q escapes its base directory", errs.ErrInvalidArgument, name)
	}
	underTestdata := strings.HasPrefix(name, fixtureCorpusCommittedPrefix)
	if committed && !underTestdata {
		return fmt.Errorf("%w: committed fixture file %q must live under %s", errs.ErrInvalidArgument, name, fixtureCorpusCommittedPrefix)
	}
	if !committed && underTestdata {
		return fmt.Errorf("%w: download fixture file %q must not claim a committed path", errs.ErrInvalidArgument, name)
	}
	return nil
}

func validateFixtureLicense(value string) error {
	for i := 0; i < len(value); i++ {
		c := value[i]
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '.' || c == '+' || c == '-'
		if !ok {
			return fmt.Errorf("%w: fixture license %q must be an SPDX-like identifier", errs.ErrInvalidArgument, value)
		}
	}
	return nil
}

// validateFixtureSourceRevision menolak ref yang bisa berubah (main,
// latest, atau tag) dan menerima commit 40-hex, penanda sintetis repo,
// atau penanda spesifikasi.
func validateFixtureSourceRevision(value string) error {
	if err := validateArtifactContractString(value, 128, "fixture source revision", false); err != nil {
		return err
	}
	if len(value) == 40 && isLowercaseHex(value) {
		return nil
	}
	if strings.HasPrefix(value, "synthetic:") && len(value) > len("synthetic:")+8 {
		return nil
	}
	if strings.HasPrefix(value, "spec:") && len(value) > len("spec:")+4 {
		return nil
	}
	return fmt.Errorf("%w: fixture source revision %q must be an immutable 40-hex commit, synthetic:<id>, or spec:<id>", errs.ErrInvalidArgument, value)
}

func isLowercaseHex(value string) bool {
	for i := 0; i < len(value); i++ {
		c := value[i]
		if c >= '0' && c <= '9' || c >= 'a' && c <= 'f' {
			continue
		}
		return false
	}
	return true
}

// FixtureCorpus adalah daftar fixture T43.1 yang terurut deterministik
// berdasarkan ID.
type FixtureCorpus struct {
	SchemaVersion int             `json:"schema_version"`
	Fixtures      []FixtureRecord `json:"fixtures"`
}

// Validate memeriksa versi skema, setiap record, dan urutan unik ID.
func (c FixtureCorpus) Validate() error {
	if c.SchemaVersion != FixtureCorpusSchemaVersion {
		return fmt.Errorf("%w: fixture corpus schema version %d, want %d", errs.ErrUnsupportedSerializationVersion, c.SchemaVersion, FixtureCorpusSchemaVersion)
	}
	if len(c.Fixtures) == 0 {
		return fmt.Errorf("%w: fixture corpus has no fixtures", errs.ErrInvalidArgument)
	}
	for i := range c.Fixtures {
		if err := c.Fixtures[i].Validate(); err != nil {
			return fmt.Errorf("fixture %d: %w", i, err)
		}
		if i > 0 && c.Fixtures[i-1].ID >= c.Fixtures[i].ID {
			return fmt.Errorf("%w: fixture corpus records must be sorted by unique id", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// Clone mengembalikan korpus salinan bebas alias.
func (c FixtureCorpus) Clone() FixtureCorpus {
	out := FixtureCorpus{SchemaVersion: c.SchemaVersion}
	out.Fixtures = make([]FixtureRecord, len(c.Fixtures))
	for i := range c.Fixtures {
		out.Fixtures[i] = c.Fixtures[i].Clone()
	}
	return out
}

// InteropFixtureCorpus merakit korpus T43.1 dari record yang dihasilkan
// generator terverifikasi dan mengurutkannya menurut ID. Setiap record
// diklon dalam (termasuk daftar berkasnya) sehingga pemanggil tidak dapat
// memutasi state paket melalui hasil yang dikembalikan. Record unduhan
// tetap disertakan sebagai pin, tetapi byte-nya tidak pernah masuk repo.
func InteropFixtureCorpus() FixtureCorpus {
	fixtures := make([]FixtureRecord, 0, 64)
	for _, group := range [][]FixtureRecord{
		fixtureCorpusContainerRecords,
		fixtureCorpusArrayRecords,
		fixtureCorpusGraphRecords,
		fixtureCorpusMigrationRecords,
		fixtureCorpusDownloadRecords,
	} {
		for _, record := range group {
			fixtures = append(fixtures, record.Clone())
		}
	}
	sort.Slice(fixtures, func(i, j int) bool { return fixtures[i].ID < fixtures[j].ID })
	return FixtureCorpus{SchemaVersion: FixtureCorpusSchemaVersion, Fixtures: fixtures}
}
