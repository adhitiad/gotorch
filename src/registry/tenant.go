package registry

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// principalIfPresent mengembalikan principal kontekstual bila ada.
// Mode tanpa principal adalah mode lokal tepercaya in-process
// (pemanggil library itu sendiri); mode itu mempertahankan perilaku
// lama. Principal yang hadir tetapi tidak valid selalu ditolak.
func principalIfPresent(ctx context.Context) (identity.Principal, bool, error) {
	p, ok := identity.PrincipalFromContext(ctx)
	if !ok {
		return identity.Principal{}, false, nil
	}
	if err := p.Validate(); err != nil {
		return identity.Principal{}, true, fmt.Errorf("%w: authenticated principal is invalid", errs.ErrUnauthenticated)
	}
	return p, true, nil
}

// authorizeEntryAccess menegakkan owner tenant satu entri terhadap
// principal kontekstual. Entri tanpa owner adalah model bersama
// lokal dan terlihat oleh semua principal; entri berowner hanya
// terlihat oleh principal dari tenant yang sama (dan principal/
// service yang terdaftar pada owner bila ada).
func authorizeEntryAccess(entry Entry, p identity.Principal, present bool) error {
	if entry.Owner == nil || !present {
		return nil
	}
	if !entry.Owner.MatchesPrincipal(p) {
		return fmt.Errorf("%w: model entry belongs to another tenant", errs.ErrTenantMismatch)
	}
	return nil
}

// LookupContext adalah Lookup dengan penegakan tenant owner dari
// principal di konteks. Penolakan mengembalikan error, bukan
// "tidak ditemukan", agar kegagalan otorisasi tidak menyamar
// sebagai ketiadaan entri.
func (r *Registry) LookupContext(ctx context.Context, name string) (Entry, bool, error) {
	if ctx == nil {
		return Entry{}, false, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return Entry{}, false, err
	}
	p, present, err := principalIfPresent(ctx)
	if err != nil {
		return Entry{}, false, err
	}
	entry, ok := r.Lookup(name)
	if !ok {
		return Entry{}, false, nil
	}
	if err := authorizeEntryAccess(entry, p, present); err != nil {
		return Entry{}, false, err
	}
	return entry, true, nil
}

// ResolveContext adalah Resolve dengan penegakan tenant owner yang
// sama seperti LookupContext.
func (r *Registry) ResolveContext(ctx context.Context, ref string) (Entry, bool, error) {
	if ctx == nil {
		return Entry{}, false, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return Entry{}, false, err
	}
	p, present, err := principalIfPresent(ctx)
	if err != nil {
		return Entry{}, false, err
	}
	entry, ok := r.Resolve(ref)
	if !ok {
		return Entry{}, false, nil
	}
	if err := authorizeEntryAccess(entry, p, present); err != nil {
		return Entry{}, false, err
	}
	return entry, true, nil
}

// EntriesContext mengembalikan entri yang boleh dilihat principal
// kontekstual: semua entri pada mode lokal tanpa principal, atau
// entri tanpa owner ditambah entri milik tenant principal.
func (r *Registry) EntriesContext(ctx context.Context) ([]Entry, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, present, err := principalIfPresent(ctx)
	if err != nil {
		return nil, err
	}
	entries := r.Entries()
	if !present {
		return entries, nil
	}
	out := entries[:0]
	for _, entry := range entries {
		if entry.Owner == nil || entry.Owner.MatchesPrincipal(p) {
			out = append(out, entry)
		}
	}
	return out, nil
}

// RemoveByTenant menghapus semua entri milik satu tenant dan
// mengembalikan jumlah yang dihapus. Ini operasi level library
// tanpa pemeriksaan principal; boundary terotentikasi memakai
// LocalProvider.RemoveTenant.
func (r *Registry) RemoveByTenant(tenant identity.TenantID) int {
	if r == nil || tenant.IsZero() {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	removed := 0
	for name, entry := range r.entries {
		if entry.Owner != nil && entry.Owner.TenantID == tenant {
			delete(r.entries, name)
			removed++
		}
	}
	return removed
}
