package rag

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// MediaType adalah jenis media sumber yang didukung ingestion awal.
type MediaType string

const (
	MediaTextPlain MediaType = "text/plain"
	MediaMarkdown  MediaType = "text/markdown"
)

// Validate memeriksa media type termasuk himpunan ingestion awal. Format
// lain ditolak eksplisit sampai parser dan batas keamanannya sendiri ada.
func (m MediaType) Validate() error {
	switch m {
	case MediaTextPlain, MediaMarkdown:
		return nil
	default:
		return fmt.Errorf("%w: unsupported ingestion media type %q", errs.ErrUnsupportedOperation, m)
	}
}

func validID(id string) bool {
	if id == "" || len(id) > 128 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		isLetter := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		isDigit := c >= '0' && c <= '9'
		if i == 0 {
			if !isLetter && !isDigit {
				return false
			}
			continue
		}
		if !isLetter && !isDigit && c != '-' && c != '_' && c != '.' {
			return false
		}
	}
	return true
}

func validateID(kind, id string) error {
	if !validID(id) {
		return fmt.Errorf("%w: %s id %q invalid", errs.ErrInvalidArgument, kind, id)
	}
	return nil
}

// Source adalah asal dokumen eksternal (file koleksi, basis pengetahuan,
// dsb) milik satu tenant.
type Source struct {
	ID        string
	URI       string
	TenantID  string
	MediaType MediaType
}

// Validate memeriksa kontrak source.
func (s Source) Validate() error {
	if err := validateID("source", s.ID); err != nil {
		return err
	}
	if strings.TrimSpace(s.URI) == "" {
		return fmt.Errorf("%w: source uri is required", errs.ErrInvalidArgument)
	}
	if err := s.MediaType.Validate(); err != nil {
		return err
	}
	return nil
}

// Document adalah dokumen logis yang dapat memiliki banyak revisi.
type Document struct {
	ID       string
	SourceID string
	TenantID string
	Title    string
}

// Validate memeriksa kontrak document.
func (d Document) Validate() error {
	if err := validateID("document", d.ID); err != nil {
		return err
	}
	if err := validateID("source", d.SourceID); err != nil {
		return err
	}
	return nil
}

// Revision adalah satu versi dokumen yang teridentifikasi oleh digest
// kontennya. ID revisi diturunkan deterministik dari document ID + digest,
// sehingga re-ingesti konten yang sama menghasilkan revisi yang sama.
type Revision struct {
	ID         string
	DocumentID string
	SourceID   string
	TenantID   string
	Digest     string // sha256 hex atas byte sumber mentah
	MediaType  MediaType
	ByteSize   int64
}

// Validate memeriksa kontrak revision.
func (r Revision) Validate() error {
	if err := validateID("document", r.DocumentID); err != nil {
		return err
	}
	if err := validateID("source", r.SourceID); err != nil {
		return err
	}
	if len(r.Digest) != 64 {
		return fmt.Errorf("%w: revision digest must be 64 hex chars", errs.ErrInvalidArgument)
	}
	for _, c := range r.Digest {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return fmt.Errorf("%w: revision digest must be lowercase hex", errs.ErrInvalidArgument)
		}
	}
	if err := r.MediaType.Validate(); err != nil {
		return err
	}
	if r.ByteSize < 0 {
		return fmt.Errorf("%w: revision byte size must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// Provenance menelusurkan satu chunk kembali ke span persisnya dalam
// sumber revisi tertentu. Start/End adalah offset byte ke dalam teks
// sumber yang telah didekode UTF-8; invarian: chunk.Text == source[Start:End].
type Provenance struct {
	SourceID   string
	DocumentID string
	RevisionID string
	ChunkID    string
	StartByte  int64
	EndByte    int64
}

// Chunk adalah satu potongan teks dari satu revisi dengan provenance penuh.
type Chunk struct {
	ID         string
	Provenance Provenance
	Index      int
	Text       string
	Digest     string // sha256 hex atas teks chunk
	Metadata   map[string]string
}

// TenantID mengembalikan tenant pemilik chunk (dari metadata provenance
// yang disimpan pada ingestion).
func (c Chunk) TenantID() string { return c.Metadata["tenant_id"] }

// TextRecord memetakan chunk ke record yang dapat diindeks embedder,
// dengan kunci provenance digabung ke metadata (kunci provenance menang).
func (c Chunk) TextRecord() TextRecord {
	metadata := cloneMetadata(c.Metadata)
	if metadata == nil {
		metadata = map[string]string{}
	}
	metadata["tenant_id"] = c.TenantID()
	metadata["source_id"] = c.Provenance.SourceID
	metadata["document_id"] = c.Provenance.DocumentID
	metadata["revision_id"] = c.Provenance.RevisionID
	metadata["chunk_id"] = c.ID
	metadata["start_byte"] = strconv.FormatInt(c.Provenance.StartByte, 10)
	metadata["end_byte"] = strconv.FormatInt(c.Provenance.EndByte, 10)
	return TextRecord{ID: c.ID, Text: c.Text, Metadata: metadata}
}

// IngestionLimits membatasi ingestion sebelum embedding apa pun terjadi.
type IngestionLimits struct {
	MaxSourceBytes    int64
	MaxChunks         int
	MaxChunkBytes     int
	ChunkOverlapBytes int
	MinChunkBytes     int
}

// DefaultIngestionLimits mengembalikan batas ingestion awal yang konservatif.
func DefaultIngestionLimits() IngestionLimits {
	return IngestionLimits{
		MaxSourceBytes:    4 << 20,
		MaxChunks:         10000,
		MaxChunkBytes:     512,
		ChunkOverlapBytes: 64,
	}
}

// Validate memeriksa limit ingestion konsisten.
func (l IngestionLimits) Validate() error {
	if l.MaxSourceBytes <= 0 {
		return fmt.Errorf("%w: ingestion max source bytes must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxChunks <= 0 {
		return fmt.Errorf("%w: ingestion max chunks must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxChunkBytes <= 0 {
		return fmt.Errorf("%w: ingestion max chunk bytes must be positive", errs.ErrInvalidArgument)
	}
	if l.ChunkOverlapBytes < 0 || l.ChunkOverlapBytes >= l.MaxChunkBytes {
		return fmt.Errorf("%w: ingestion chunk overlap must be in [0,max chunk bytes)", errs.ErrInvalidArgument)
	}
	if l.MinChunkBytes < 0 || l.MinChunkBytes > l.MaxChunkBytes {
		return fmt.Errorf("%w: ingestion min chunk bytes must be in [0,max chunk bytes]", errs.ErrInvalidArgument)
	}
	return nil
}

// IngestOptions mengidentifikasi dokumen yang di-ingest.
type IngestOptions struct {
	SourceID   string
	DocumentID string
	TenantID   string
	Title      string
	MediaType  MediaType
	Limits     IngestionLimits // nol berarti DefaultIngestionLimits
	Metadata   map[string]string
}

func (o IngestOptions) limits() IngestionLimits {
	if o.Limits.MaxSourceBytes == 0 && o.Limits.MaxChunks == 0 && o.Limits.MaxChunkBytes == 0 {
		return DefaultIngestionLimits()
	}
	return o.Limits
}

// IngestResult adalah hasil ingestion satu sumber.
type IngestResult struct {
	Document *Document
	Revision *Revision
	Chunks   []Chunk
}

// Ingest membaca satu sumber teks/Markdown terbatas, memvalidasinya,
// dan memotongnya menjadi chunk deterministik dengan provenance.
// Ia tidak meng-embed apa pun; limit ditegakkan sebelum chunk dihasilkan.
func Ingest(ctx context.Context, reader io.Reader, opts IngestOptions) (*IngestResult, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if reader == nil {
		return nil, fmt.Errorf("%w: ingestion reader is nil", errs.ErrInvalidArgument)
	}
	if err := validateID("source", opts.SourceID); err != nil {
		return nil, err
	}
	if err := validateID("document", opts.DocumentID); err != nil {
		return nil, err
	}
	if err := opts.MediaType.Validate(); err != nil {
		return nil, err
	}
	limits := opts.limits()
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	raw, err := io.ReadAll(io.LimitReader(reader, limits.MaxSourceBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read ingestion source: %w", err)
	}
	if int64(len(raw)) > limits.MaxSourceBytes {
		return nil, fmt.Errorf("%w: ingestion source %d bytes exceeds limit %d", errs.ErrResourceExhausted, len(raw), limits.MaxSourceBytes)
	}
	if len(raw) == 0 {
		return nil, fmt.Errorf("%w: ingestion source is empty", errs.ErrInvalidArgument)
	}
	if !utf8.Valid(raw) {
		return nil, fmt.Errorf("%w: ingestion source is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	text := string(raw)
	spans, err := chunkSpans(text, limits)
	if err != nil {
		return nil, err
	}
	if len(spans) == 0 {
		return nil, fmt.Errorf("%w: ingestion source produced no chunks", errs.ErrInvalidArgument)
	}
	sum := sha256.Sum256(raw)
	digest := hex.EncodeToString(sum[:])
	revisionID := opts.DocumentID + "@" + digest[:12]
	document := &Document{ID: opts.DocumentID, SourceID: opts.SourceID, TenantID: opts.TenantID, Title: opts.Title}
	revision := &Revision{
		ID: revisionID, DocumentID: opts.DocumentID, SourceID: opts.SourceID,
		TenantID: opts.TenantID, Digest: digest, MediaType: opts.MediaType, ByteSize: int64(len(raw)),
	}
	chunks := make([]Chunk, len(spans))
	for i, span := range spans {
		chunkText := text[span.start:span.end]
		chunkSum := sha256.Sum256([]byte(chunkText))
		chunkID := fmt.Sprintf("%s#%d", revisionID, i)
		chunks[i] = Chunk{
			ID: chunkID,
			Provenance: Provenance{
				SourceID: opts.SourceID, DocumentID: opts.DocumentID,
				RevisionID: revisionID, ChunkID: chunkID,
				StartByte: span.start, EndByte: span.end,
			},
			Index:    i,
			Text:     chunkText,
			Digest:   hex.EncodeToString(chunkSum[:]),
			Metadata: cloneMetadata(opts.Metadata),
		}
		// Tenant dicatat dari provenance ingestion, bukan dari metadata
		// bebas, agar filter tenant tidak bergantung pada isi sumber.
		if chunks[i].Metadata == nil {
			chunks[i].Metadata = map[string]string{}
		}
		chunks[i].Metadata["tenant_id"] = opts.TenantID
	}
	return &IngestResult{Document: document, Revision: revision, Chunks: chunks}, nil
}
