package gateway

import (
	"context"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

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
