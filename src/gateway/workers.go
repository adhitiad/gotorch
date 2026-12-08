package gateway

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// DefaultLeaseTTL adalah masa lease default. Nilainya selaras dengan
// HeartbeatTimeout default distributed.ResourceLimits.
const DefaultLeaseTTL = 15 * time.Second

// ModelState adalah state muat model pada satu registrasi. State ini
// terpisah dari liveness proses: heartbeat segar dengan state loading
// TIDAK membuat worker eligible.
type ModelState string

const (
	ModelLoading  ModelState = "loading"
	ModelReady    ModelState = "ready"
	ModelDraining ModelState = "draining"
	ModelUnloaded ModelState = "unloaded"
)

func validTransition(from, to ModelState) bool {
	switch from {
	case ModelLoading:
		return to == ModelReady || to == ModelDraining || to == ModelUnloaded
	case ModelReady:
		return to == ModelDraining || to == ModelUnloaded
	case ModelDraining:
		return to == ModelUnloaded
	default:
		return false
	}
}

// DirectoryOptions mengontrol direktori worker.
type DirectoryOptions struct {
	// LeaseTTL adalah masa berlaku lease per heartbeat/registrasi.
	// Nol berarti DefaultLeaseTTL.
	LeaseTTL time.Duration
	// Now adalah sumber waktu direktori (default time.Now). Pengujian
	// deterministik dapat menyuntikkan jam palsu.
	Now func() time.Time
	// AuditSink, bila diisi, menerima event audit kontrol worker
	// (register/heartbeat/ready/drain/unload/deregister/expired).
	AuditSink AuditSink
}

// RegistrationView adalah snapshot satu registrasi termasuk status lease
// terhitung saat snapshot dibuat.
type RegistrationView struct {
	Descriptor     CapabilityDescriptor
	State          ModelState
	LeaseExpiresAt time.Time
	Expired        bool
}

// EligibilityQuery mendefinisikan syarat minimum routing. ModelID wajib.
// Platform kosong berarti platform apa pun; nol pada MinContextLimit /
// MinMemoryBytes berarti tanpa minimum.
type EligibilityQuery struct {
	ModelID          string
	Task             Task
	MinContextLimit  int
	MinMemoryBytes   int64
	Platform         string
	Quantization     string
	RequiredOperator []string
}

// Validate memeriksa query kelayakan.
func (q EligibilityQuery) Validate() error {
	if !validModelID(q.ModelID) {
		return fmt.Errorf("%w: invalid query model id %q", errs.ErrInvalidArgument, q.ModelID)
	}
	if err := q.Task.Validate(); err != nil {
		return err
	}
	if q.MinContextLimit < 0 || q.MinMemoryBytes < 0 {
		return fmt.Errorf("%w: query minimums must be non-negative", errs.ErrInvalidArgument)
	}
	if q.Platform != "" && !validPlatform(q.Platform) {
		return fmt.Errorf("%w: invalid query platform %q", errs.ErrInvalidArgument, q.Platform)
	}
	if q.Quantization != "" && !validToken(q.Quantization, 64) {
		return fmt.Errorf("%w: invalid query quantization %q", errs.ErrInvalidArgument, q.Quantization)
	}
	for _, op := range q.RequiredOperator {
		if !validToken(op, 128) {
			return fmt.Errorf("%w: invalid required operator %q", errs.ErrInvalidArgument, op)
		}
	}
	return nil
}

type workerRecord struct {
	descriptor CapabilityDescriptor
	state      ModelState
	leaseUntil time.Time
}

func (r *workerRecord) view(now time.Time) RegistrationView {
	return RegistrationView{
		Descriptor:     cloneDescriptor(r.descriptor),
		State:          r.state,
		LeaseExpiresAt: r.leaseUntil,
		Expired:        !now.Before(r.leaseUntil),
	}
}

func cloneDescriptor(d CapabilityDescriptor) CapabilityDescriptor {
	out := d
	out.Operators = append([]string(nil), d.Operators...)
	out.Tasks = append([]Task(nil), d.Tasks...)
	return out
}

// Directory adalah direktori kapabilitas worker serving. Registrasi
// hanya diterima bila autentikasi (bila dikonfigurasi) lolos, descriptor
// valid, dan Verifier menerima bukti kapabilitasnya. Re-registrasi
// worker+model yang sama mengganti descriptor dan mengembalikan state
// ke loading: ready harus dicapai ulang lewat MarkReady yang memverifikasi
// ulang. Aman untuk pemakaian bersamaan.
type Directory struct {
	mu       sync.RWMutex
	verifier Verifier
	auth     WorkerAuthenticator
	leaseTTL time.Duration
	now      func() time.Time
	audit    AuditSink
	records  map[string]*workerRecord
}

func (d *Directory) emitAudit(action, workerID, modelID, outcome string) {
	if d.audit == nil {
		return
	}
	d.audit(AuditEvent{Time: d.now(), WorkerID: workerID, Action: action, ModelID: modelID, Outcome: outcome})
}

func dirKey(workerID, modelID string) string { return workerID + "\x00" + modelID }

// NewDirectory membuat direktori. Verifier wajib non-nil: tanpa bukti
// kapabilitas tidak ada registrasi yang diterima. Authenticator boleh
// nil hanya untuk mode lokal in-process (pemanggil Register adalah kode
// tepercaya di proses yang sama); deployment jaringan wajib memasangnya.
func NewDirectory(verifier Verifier, auth WorkerAuthenticator, opts DirectoryOptions) (*Directory, error) {
	if verifier == nil {
		return nil, fmt.Errorf("%w: %w: capability verifier is required", ErrCapabilityRejected, errs.ErrInvalidArgument)
	}
	ttl := opts.LeaseTTL
	if ttl == 0 {
		ttl = DefaultLeaseTTL
	}
	if ttl < 0 {
		return nil, fmt.Errorf("%w: lease ttl must be non-negative", errs.ErrInvalidArgument)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &Directory{
		verifier: verifier, auth: auth, leaseTTL: ttl, now: now,
		audit:   opts.AuditSink,
		records: map[string]*workerRecord{},
	}, nil
}

// authenticate mengembalikan identitas terautentikasi, atau identitas
// kosong dalam mode lokal tanpa authenticator. Bila authenticator ada,
// identitas hasil wajib sama dengan workerID tujuan.
func (d *Directory) authenticate(ctx context.Context, credential, workerID string) error {
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if d.auth == nil {
		return nil
	}
	id, err := d.auth.Authenticate(ctx, credential)
	if err != nil {
		if isUnauthorized(err) {
			return err
		}
		return fmt.Errorf("%w: %w", ErrWorkerUnauthorized, err)
	}
	if id.ID != workerID {
		return fmt.Errorf("%w: authenticated identity %q does not match worker %q", ErrWorkerUnauthorized, id.ID, workerID)
	}
	return nil
}

func isUnauthorized(err error) bool {
	return errors.Is(err, ErrWorkerUnauthorized)
}

func (d *Directory) verify(ctx context.Context, desc CapabilityDescriptor) error {
	if err := d.verifier.Verify(ctx, desc); err != nil {
		return fmt.Errorf("%w: %w", ErrCapabilityRejected, err)
	}
	return nil
}

// Register menerima satu descriptor terverifikasi dengan state awal
// loading dan lease baru. Mengembalikan view registrasi tersimpan.
func (d *Directory) Register(ctx context.Context, credential string, desc CapabilityDescriptor) (RegistrationView, error) {
	desc = desc.normalized()
	if err := d.authenticate(ctx, credential, desc.WorkerID); err != nil {
		d.emitAudit("worker.register", desc.WorkerID, desc.ModelID, "denied")
		return RegistrationView{}, err
	}
	if err := desc.Validate(); err != nil {
		d.emitAudit("worker.register", desc.WorkerID, desc.ModelID, "error")
		return RegistrationView{}, err
	}
	if err := d.verify(ctx, desc); err != nil {
		d.emitAudit("worker.register", desc.WorkerID, desc.ModelID, "denied")
		return RegistrationView{}, err
	}
	now := d.now()
	rec := &workerRecord{descriptor: cloneDescriptor(desc), state: ModelLoading, leaseUntil: now.Add(d.leaseTTL)}
	d.mu.Lock()
	d.records[dirKey(desc.WorkerID, desc.ModelID)] = rec
	view := rec.view(now)
	d.mu.Unlock()
	d.emitAudit("worker.register", desc.WorkerID, desc.ModelID, "ok")
	return view, nil
}

// Heartbeat memperbarui lease satu registrasi. Lease yang sudah kedaluwarsa
// ditolak dan record-nya dihapus (worker wajib registrasi ulang); lease
// segar tidak mengubah state model.
func (d *Directory) Heartbeat(ctx context.Context, credential, workerID, modelID string) error {
	if err := d.authenticate(ctx, credential, workerID); err != nil {
		d.emitAudit("worker.heartbeat", workerID, modelID, "denied")
		return err
	}
	now := d.now()
	var resultErr error
	d.mu.Lock()
	rec, ok := d.records[dirKey(workerID, modelID)]
	switch {
	case !ok:
		resultErr = fmt.Errorf("%w: worker %q model %q", ErrWorkerNotRegistered, workerID, modelID)
	case !now.Before(rec.leaseUntil):
		delete(d.records, dirKey(workerID, modelID))
		resultErr = fmt.Errorf("%w: worker %q model %q lease expired", ErrWorkerNotRegistered, workerID, modelID)
	case rec.state == ModelUnloaded:
		resultErr = fmt.Errorf("%w: worker %q model %q is unloaded", errs.ErrInvalidState, workerID, modelID)
	default:
		rec.leaseUntil = now.Add(d.leaseTTL)
	}
	d.mu.Unlock()
	if resultErr != nil {
		d.emitAudit("worker.heartbeat", workerID, modelID, "error")
		return resultErr
	}
	d.emitAudit("worker.heartbeat", workerID, modelID, "ok")
	return nil
}

// transition menerapkan transisi state terverifikasi-akses. Bila verify
// true, verifier dijalankan ulang terhadap descriptor tersimpan sebelum
// transisi (gerbang ready).
func (d *Directory) transition(ctx context.Context, credential, workerID, modelID string, to ModelState, verify bool) (err error) {
	defer func() {
		outcome := "ok"
		switch {
		case err == nil:
		case isUnauthorized(err):
			outcome = "denied"
		default:
			outcome = "error"
		}
		d.emitAudit("worker."+string(to), workerID, modelID, outcome)
	}()
	if err := d.authenticate(ctx, credential, workerID); err != nil {
		return err
	}
	now := d.now()
	d.mu.Lock()
	rec, ok := d.records[dirKey(workerID, modelID)]
	if !ok {
		d.mu.Unlock()
		return fmt.Errorf("%w: worker %q model %q", ErrWorkerNotRegistered, workerID, modelID)
	}
	if !now.Before(rec.leaseUntil) {
		delete(d.records, dirKey(workerID, modelID))
		d.mu.Unlock()
		return fmt.Errorf("%w: worker %q model %q lease expired", ErrWorkerNotRegistered, workerID, modelID)
	}
	if !validTransition(rec.state, to) {
		from := rec.state
		d.mu.Unlock()
		return fmt.Errorf("%w: model state %q -> %q not allowed", errs.ErrInvalidState, from, to)
	}
	desc := cloneDescriptor(rec.descriptor)
	d.mu.Unlock()

	if verify {
		if err := d.verify(ctx, desc); err != nil {
			return err
		}
	}
	d.mu.Lock()
	current, ok := d.records[dirKey(workerID, modelID)]
	if !ok || current.descriptor.Digest() != desc.Digest() || !validTransition(current.state, to) {
		d.mu.Unlock()
		return fmt.Errorf("%w: registration changed during transition", errs.ErrInvalidState)
	}
	current.state = to
	d.mu.Unlock()
	return nil
}

// MarkReady menandai model siap menerima routing. Verifier dijalankan
// ulang sebagai gerbang readiness; kegagalan verifikasi meninggalkan
// state tidak berubah.
func (d *Directory) MarkReady(ctx context.Context, credential, workerID, modelID string) error {
	return d.transition(ctx, credential, workerID, modelID, ModelReady, true)
}

// BeginDrain menandai model tidak lagi eligible untuk request baru.
func (d *Directory) BeginDrain(ctx context.Context, credential, workerID, modelID string) error {
	return d.transition(ctx, credential, workerID, modelID, ModelDraining, false)
}

// MarkUnloaded menandai model selesai dimuat (terminal untuk record ini).
func (d *Directory) MarkUnloaded(ctx context.Context, credential, workerID, modelID string) error {
	return d.transition(ctx, credential, workerID, modelID, ModelUnloaded, false)
}

// Deregister menghapus satu registrasi.
func (d *Directory) Deregister(ctx context.Context, credential, workerID, modelID string) error {
	if err := d.authenticate(ctx, credential, workerID); err != nil {
		d.emitAudit("worker.deregister", workerID, modelID, "denied")
		return err
	}
	d.mu.Lock()
	_, ok := d.records[dirKey(workerID, modelID)]
	if ok {
		delete(d.records, dirKey(workerID, modelID))
	}
	d.mu.Unlock()
	if !ok {
		d.emitAudit("worker.deregister", workerID, modelID, "error")
		return fmt.Errorf("%w: worker %q model %q", ErrWorkerNotRegistered, workerID, modelID)
	}
	d.emitAudit("worker.deregister", workerID, modelID, "ok")
	return nil
}

// SweepExpired menghapus semua record dengan lease kedaluwarsa dan
// mengembalikan jumlahnya.
func (d *Directory) SweepExpired() int {
	now := d.now()
	type expiredRef struct{ workerID, modelID string }
	var refs []expiredRef
	d.mu.Lock()
	for key, rec := range d.records {
		if !now.Before(rec.leaseUntil) {
			delete(d.records, key)
			refs = append(refs, expiredRef{rec.descriptor.WorkerID, rec.descriptor.ModelID})
		}
	}
	d.mu.Unlock()
	for _, ref := range refs {
		d.emitAudit("worker.expired", ref.workerID, ref.modelID, "ok")
	}
	return len(refs)
}

// Lookup mengembalikan snapshot satu registrasi; Expired terhitung dari
// jam direktori saat pemanggilan.
func (d *Directory) Lookup(workerID, modelID string) (RegistrationView, bool) {
	now := d.now()
	d.mu.RLock()
	defer d.mu.RUnlock()
	rec, ok := d.records[dirKey(workerID, modelID)]
	if !ok {
		return RegistrationView{}, false
	}
	return rec.view(now), true
}

// List mengembalikan semua registrasi terurut worker lalu model.
func (d *Directory) List() []RegistrationView {
	now := d.now()
	d.mu.RLock()
	views := make([]RegistrationView, 0, len(d.records))
	for _, rec := range d.records {
		views = append(views, rec.view(now))
	}
	d.mu.RUnlock()
	sort.Slice(views, func(i, j int) bool {
		if views[i].Descriptor.WorkerID != views[j].Descriptor.WorkerID {
			return views[i].Descriptor.WorkerID < views[j].Descriptor.WorkerID
		}
		return views[i].Descriptor.ModelID < views[j].Descriptor.ModelID
	})
	return views
}

// Eligible mengembalikan descriptor worker yang READY, lease segar, dan
// memenuhi semua syarat query, terurut deterministik (worker, model,
// revision). Inilah satu-satunya gerbang kelayakan routing: registrasi
// loading, draining, unloaded, atau lease kedaluwarsa tidak pernah masuk.
func (d *Directory) Eligible(ctx context.Context, q EligibilityQuery) ([]CapabilityDescriptor, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := q.Validate(); err != nil {
		return nil, err
	}
	now := d.now()
	d.mu.RLock()
	out := make([]CapabilityDescriptor, 0)
	for _, rec := range d.records {
		desc := rec.descriptor
		if rec.state != ModelReady || !now.Before(rec.leaseUntil) {
			continue
		}
		if desc.ModelID != q.ModelID || !desc.HasTask(q.Task) {
			continue
		}
		if desc.ContextLimit < q.MinContextLimit || desc.MemoryBytes < q.MinMemoryBytes {
			continue
		}
		if q.Platform != "" && desc.Platform != q.Platform {
			continue
		}
		if q.Quantization != "" && desc.Quantization != q.Quantization {
			continue
		}
		if !desc.HasOperators(q.RequiredOperator) {
			continue
		}
		out = append(out, cloneDescriptor(desc))
	}
	d.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].WorkerID != out[j].WorkerID {
			return out[i].WorkerID < out[j].WorkerID
		}
		if out[i].ModelID != out[j].ModelID {
			return out[i].ModelID < out[j].ModelID
		}
		return out[i].ModelRevision < out[j].ModelRevision
	})
	return out, nil
}
