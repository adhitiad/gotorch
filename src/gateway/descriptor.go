package gateway

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/distributed"
	"github.com/adhitiad/gotorch/src/errs"
)

// Error sentinel direktori worker. Pemanggil membedakan kegagalan
// autentikasi, penolakan kapabilitas, dan worker tak terdaftar dengan
// errors.Is.
var (
	ErrWorkerUnauthorized  = errors.New("gotorch: gateway worker unauthorized")
	ErrCapabilityRejected  = errors.New("gotorch: gateway capability rejected")
	ErrWorkerNotRegistered = errors.New("gotorch: gateway worker not registered")
)

// CapabilitySchemaVersion adalah versi skema CapabilityDescriptor yang
// didukung direktori ini.
const CapabilitySchemaVersion = 1

// maxCapabilityOperators membatasi jumlah operator satu descriptor agar
// worker terautentikasi tidak dapat memaksa direktori menyimpan/mengurutkan
// slice operator tanpa batas.
const maxCapabilityOperators = 4096

// Task adalah kapabilitas tugas yang diiklankan worker.
type Task string

const (
	TaskChat       Task = "chat"
	TaskEmbeddings Task = "embeddings"
)

func (t Task) Validate() error {
	switch t {
	case TaskChat, TaskEmbeddings:
		return nil
	default:
		return fmt.Errorf("%w: unknown task %q", errs.ErrInvalidArgument, t)
	}
}

// CapabilityDescriptor adalah iklan kapabilitas satu worker untuk satu
// model. Descriptor adalah klaim worker: ia hanya boleh dipakai routing
// setelah Verifier direktori menerimanya dan worker mencapai state ready
// dengan lease segar (lihat Directory).
type CapabilityDescriptor struct {
	SchemaVersion int      `json:"schema_version"`
	WorkerID      string   `json:"worker_id"`
	ModelID       string   `json:"model_id"`
	ModelRevision string   `json:"model_revision"`
	Architecture  string   `json:"architecture"`
	Tokenizer     string   `json:"tokenizer"`
	Quantization  string   `json:"quantization"`
	Operators     []string `json:"operators,omitempty"`
	ContextLimit  int      `json:"context_limit"`
	Platform      string   `json:"platform"`
	MemoryBytes   int64    `json:"memory_bytes"`
	MaxConcurrent int      `json:"max_concurrent"`
	Tasks         []Task   `json:"tasks"`
}

func validToken(s string, maxLen int) bool {
	if s == "" || len(s) > maxLen {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		ok := c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-'
		if !ok {
			return false
		}
	}
	return true
}

func validRevision(s string) bool {
	if s == "" || len(s) > 128 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '.' || c == '_' || c == '-' || c == '@' || c == ':'
		if !ok {
			return false
		}
	}
	return true
}

func validPlatform(s string) bool {
	parts := strings.Split(s, "/")
	if len(parts) != 2 {
		return false
	}
	return validToken(parts[0], 32) && validToken(parts[1], 32)
}

// Validate memeriksa invarian descriptor apa adanya: skema didukung,
// identitas ada, field kapabilitas terisi dengan token legal, tasks
// himpunan tertutup tanpa duplikat, limits positif.
func (d CapabilityDescriptor) Validate() error {
	if d.SchemaVersion != CapabilitySchemaVersion {
		return fmt.Errorf("%w: unsupported capability schema version %d", errs.ErrInvalidArgument, d.SchemaVersion)
	}
	if !validModelID(d.WorkerID) {
		return fmt.Errorf("%w: invalid worker id %q", errs.ErrInvalidArgument, d.WorkerID)
	}
	if !validModelID(d.ModelID) {
		return fmt.Errorf("%w: invalid model id %q", errs.ErrInvalidArgument, d.ModelID)
	}
	if !validRevision(d.ModelRevision) {
		return fmt.Errorf("%w: invalid model revision", errs.ErrInvalidArgument)
	}
	if !validToken(d.Architecture, 64) {
		return fmt.Errorf("%w: invalid architecture %q", errs.ErrInvalidArgument, d.Architecture)
	}
	if !validToken(d.Tokenizer, 128) {
		return fmt.Errorf("%w: invalid tokenizer id %q", errs.ErrInvalidArgument, d.Tokenizer)
	}
	if !validToken(d.Quantization, 64) {
		return fmt.Errorf("%w: invalid quantization %q", errs.ErrInvalidArgument, d.Quantization)
	}
	seenOps := map[string]bool{}
	if len(d.Operators) > maxCapabilityOperators {
		return fmt.Errorf("%w: operator count %d exceeds maximum %d", errs.ErrInvalidArgument, len(d.Operators), maxCapabilityOperators)
	}
	for _, op := range d.Operators {
		if !validToken(op, 128) {
			return fmt.Errorf("%w: invalid operator %q", errs.ErrInvalidArgument, op)
		}
		if seenOps[op] {
			return fmt.Errorf("%w: duplicate operator %q", errs.ErrInvalidArgument, op)
		}
		seenOps[op] = true
	}
	if d.ContextLimit < 1 {
		return fmt.Errorf("%w: context limit must be positive", errs.ErrInvalidArgument)
	}
	if !validPlatform(d.Platform) {
		return fmt.Errorf("%w: platform %q must have form os/arch", errs.ErrInvalidArgument, d.Platform)
	}
	if d.MemoryBytes < 1 {
		return fmt.Errorf("%w: memory bytes must be positive", errs.ErrInvalidArgument)
	}
	if d.MaxConcurrent < 1 {
		return fmt.Errorf("%w: max concurrent must be positive", errs.ErrInvalidArgument)
	}
	if len(d.Tasks) == 0 {
		return fmt.Errorf("%w: tasks must not be empty", errs.ErrInvalidArgument)
	}
	seenTasks := map[Task]bool{}
	for _, t := range d.Tasks {
		if err := t.Validate(); err != nil {
			return err
		}
		if seenTasks[t] {
			return fmt.Errorf("%w: duplicate task %q", errs.ErrInvalidArgument, t)
		}
		seenTasks[t] = true
	}
	return nil
}

// normalized mengembalikan salinan kanonis: operators dan tasks terurut
// tanpa duplikat. Dipakai sebelum verifikasi dan digest.
func (d CapabilityDescriptor) normalized() CapabilityDescriptor {
	out := d
	out.Operators = sortedUnique(d.Operators)
	out.Tasks = sortedUniqueTasks(d.Tasks)
	return out
}

func sortedUnique(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	out := make([]string, len(in))
	copy(out, in)
	sort.Strings(out)
	w := 1
	for _, v := range out[1:] {
		if v != out[w-1] {
			out[w] = v
			w++
		}
	}
	return out[:w]
}

func sortedUniqueTasks(in []Task) []Task {
	if len(in) == 0 {
		return nil
	}
	out := make([]Task, len(in))
	copy(out, in)
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	w := 1
	for _, v := range out[1:] {
		if v != out[w-1] {
			out[w] = v
			w++
		}
	}
	return out[:w]
}

// Digest mengembalikan SHA-256 hex atas JSON kanonis descriptor
// ternormalisasi. Dua descriptor dengan urutan operators/tasks berbeda
// tetapi isi sama memiliki digest sama.
func (d CapabilityDescriptor) Digest() string {
	raw, err := json.Marshal(d.normalized())
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// HasTask melaporkan apakah descriptor mengiklankan task tertentu.
func (d CapabilityDescriptor) HasTask(t Task) bool {
	for _, task := range d.Tasks {
		if task == t {
			return true
		}
	}
	return false
}

// HasOperators melaporkan apakah himpunan operator descriptor mencakup
// semua operator yang diminta.
func (d CapabilityDescriptor) HasOperators(required []string) bool {
	have := make(map[string]bool, len(d.Operators))
	for _, op := range d.Operators {
		have[op] = true
	}
	for _, req := range required {
		if !have[req] {
			return false
		}
	}
	return true
}

// WorkerIdentity adalah identitas worker terautentikasi. ID memakai
// charset yang sama dengan model ID.
type WorkerIdentity struct {
	ID string `json:"id"`
}

// Validate memeriksa identitas worker.
func (id WorkerIdentity) Validate() error {
	if !validModelID(id.ID) {
		return fmt.Errorf("%w: invalid worker identity %q", errs.ErrInvalidArgument, id.ID)
	}
	return nil
}

// WorkerIdentityFromDistributed memetakan distributed.Identity existing
// ke identitas worker gateway. Pemetaan sengaja hanya mengambil WorkerID:
// semantik rank/world/epoch collective tidak bocor ke direktori serving.
func WorkerIdentityFromDistributed(id distributed.Identity) (WorkerIdentity, error) {
	if err := id.Validate(); err != nil {
		return WorkerIdentity{}, err
	}
	out := WorkerIdentity{ID: id.WorkerID}
	if err := out.Validate(); err != nil {
		return WorkerIdentity{}, err
	}
	return out, nil
}

// WorkerAuthenticator memverifikasi kredensial worker dan mengembalikan
// identitasnya. Implementasi remote (mis. mTLS) dipasok aplikasi lewat
// antarmuka ini; paket model tidak pernah melihat kredensial.
type WorkerAuthenticator interface {
	Authenticate(ctx context.Context, credential string) (WorkerIdentity, error)
}

// StaticTokenAuthenticator adalah WorkerAuthenticator berbasis peta
// token→identitas untuk deployment lokal/loopback. Perbandingan memakai
// waktu-konstan atas semua entri. Nilai token pada peta harus unik.
type StaticTokenAuthenticator struct {
	Tokens map[string]WorkerIdentity
}

// Authenticate memeriksa kredensial terhadap peta token.
func (a StaticTokenAuthenticator) Authenticate(_ context.Context, credential string) (WorkerIdentity, error) {
	if strings.TrimSpace(credential) == "" {
		return WorkerIdentity{}, fmt.Errorf("%w: invalid worker credential", ErrWorkerUnauthorized)
	}
	var matched WorkerIdentity
	found := false
	for token, id := range a.Tokens {
		if subtle.ConstantTimeCompare([]byte(credential), []byte(token)) == 1 {
			matched = id
			found = true
		}
	}
	if !found {
		return WorkerIdentity{}, fmt.Errorf("%w: invalid worker credential", ErrWorkerUnauthorized)
	}
	if err := matched.Validate(); err != nil {
		return WorkerIdentity{}, err
	}
	return matched, nil
}

// DistributedPeerAuthenticator menyesuaikan distributed.Authenticator
// existing (peerAddr adalah kredensial gateway di sini) menjadi
// WorkerAuthenticator. distributed.NoopAuthenticator hanya cocok untuk
// proses lokal/test dan bukan autentikasi jaringan.
type DistributedPeerAuthenticator struct {
	Inner distributed.Authenticator
}

// Authenticate memanggil AuthenticatePeer pada authenticator distributed.
func (a DistributedPeerAuthenticator) Authenticate(ctx context.Context, credential string) (WorkerIdentity, error) {
	if a.Inner == nil {
		return WorkerIdentity{}, fmt.Errorf("%w: %w: distributed authenticator is nil", ErrWorkerUnauthorized, errs.ErrInvalidArgument)
	}
	workerID, err := a.Inner.AuthenticatePeer(ctx, credential)
	if err != nil {
		return WorkerIdentity{}, fmt.Errorf("%w: %w", ErrWorkerUnauthorized, err)
	}
	out := WorkerIdentity{ID: string(workerID)}
	if err := out.Validate(); err != nil {
		return WorkerIdentity{}, fmt.Errorf("%w: %w", ErrWorkerUnauthorized, err)
	}
	return out, nil
}

// Verifier adalah bukti kapabilitas yang wajib diterima sebelum
// registrasi maupun sebelum ready. Implementasi aplikasi memeriksa
// digest artefak terhadap registry/manifest dan keberhasilan load model
// yang sebenarnya; direktori tidak pernah mempercayai descriptor mentah.
type Verifier interface {
	Verify(ctx context.Context, d CapabilityDescriptor) error
}

// VerifierFunc menyesuaikan fungsi biasa menjadi Verifier.
type VerifierFunc func(ctx context.Context, d CapabilityDescriptor) error

// Verify menjalankan fungsi yang dibungkus.
func (f VerifierFunc) Verify(ctx context.Context, d CapabilityDescriptor) error {
	if f == nil {
		return fmt.Errorf("%w: %w: verifier function is nil", ErrCapabilityRejected, errs.ErrInvalidArgument)
	}
	return f(ctx, d)
}

// PinnedRevisionVerifier menerima hanya descriptor yang revisinya sama
// persis dengan pin per model. Ini pemeriksaan bukti minimal tingkat
// lokal; verifikasi digest+loader penuh tetap tanggung jawab Verifier
// aplikasi untuk deployment nyata.
type PinnedRevisionVerifier struct {
	Revisions map[string]string
}

// Verify memeriksa pin revisi descriptor.
func (v PinnedRevisionVerifier) Verify(_ context.Context, d CapabilityDescriptor) error {
	want, ok := v.Revisions[d.ModelID]
	if !ok {
		return fmt.Errorf("%w: model %q has no pinned revision", ErrCapabilityRejected, d.ModelID)
	}
	if want != d.ModelRevision {
		return fmt.Errorf("%w: model %q revision %q does not match pinned %q",
			ErrCapabilityRejected, d.ModelID, d.ModelRevision, want)
	}
	return nil
}
