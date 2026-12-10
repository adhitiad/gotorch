package registry

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// Pin adalah referensi immutable yang tidak boleh di-GC.
type Pin struct {
	Name     string `json:"name"`
	Revision string `json:"revision"`
}

// RetentionPolicy mengatur GC.
type RetentionPolicy struct {
	MaxBlobs int
}

// AliasTarget adalah target alias.
type AliasTarget struct {
	Alias    string
	Name     string
	Revision string
}

// SetAlias mengatur alias mutable agar menunjuk ke entry target immutable.
// Alias tidak boleh bentrok dengan nama model lain.
func (p *LocalProvider) SetAlias(ctx context.Context, alias, targetName string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if err := validateSlug(alias, MaxTagBytes, "alias"); err != nil {
		return err
	}
	if err := validateName(targetName); err != nil {
		return err
	}
	principal, present, err := principalIfPresent(ctx)
	if err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	target, ok := p.reg.Lookup(targetName)
	if !ok {
		return fmt.Errorf("%w: unknown model %q", errs.ErrInvalidArgument, targetName)
	}
	if err := authorizeEntryAccess(target, principal, present); err != nil {
		return err
	}
	// Setiap entri lain yang saat ini memegang alias ini akan kehilangan
	// aliasnya oleh operasi ini dan juga harus terotorisasi.
	for _, e := range p.reg.Entries() {
		if e.Name == target.Name {
			continue
		}
		for _, a := range e.Aliases {
			if a == alias {
				if err := authorizeEntryAccess(e, principal, present); err != nil {
					return err
				}
			}
		}
	}
	if alias == target.Name {
		return fmt.Errorf("%w: alias conflicts with model name", errs.ErrInvalidArgument)
	}
	// remove alias from other entries
	entries := p.reg.Entries()
	rebuilt := NewRegistry()
	for _, e := range entries {
		if e.Name != target.Name {
			filtered := e.Aliases[:0]
			for _, a := range e.Aliases {
				if a != alias {
					filtered = append(filtered, a)
				}
			}
			e.Aliases = filtered
		}
		if err := rebuilt.Add(e); err != nil {
			return err
		}
	}
	// add alias to target
	nt, _ := rebuilt.Lookup(target.Name)
	has := false
	for _, a := range nt.Aliases {
		if a == alias {
			has = true
		}
	}
	if !has {
		nt.Aliases = append(nt.Aliases, alias)
		sort.Strings(nt.Aliases)
	}
	// rebuild again with updated target
	rebuilt2 := NewRegistry()
	for _, e := range rebuilt.Entries() {
		if e.Name == nt.Name {
			e = nt
		}
		if err := rebuilt2.Add(e); err != nil {
			return err
		}
	}
	if err := WriteFile(p.regPath, rebuilt2, p.limits); err != nil {
		return err
	}
	p.reg = rebuilt2
	return nil
}

// PromoteAlias adalah helper promosi alias ke target.
func (p *LocalProvider) PromoteAlias(ctx context.Context, alias, targetName string) error {
	return p.SetAlias(ctx, alias, targetName)
}

// RollbackAlias memindahkan alias ke target revision/name yang diberikan.
func (p *LocalProvider) RollbackAlias(ctx context.Context, alias, targetName string) error {
	return p.SetAlias(ctx, alias, targetName)
}

func (p *LocalProvider) pinsPath() string { return filepath.Join(p.root, "pins.json") }

// PinRevision menambah pin immutable.
func (p *LocalProvider) PinRevision(ctx context.Context, name, revision string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if err := validateName(name); err != nil {
		return err
	}
	if err := validateSlug(revision, MaxRevisionBytes, "revision"); err != nil {
		return err
	}
	principal, present, err := principalIfPresent(ctx)
	if err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if entry, ok := p.reg.Lookup(name); ok {
		if err := authorizeEntryAccess(entry, principal, present); err != nil {
			return err
		}
	}
	pins, err := p.loadPinsLocked()
	if err != nil {
		return err
	}
	for _, pin := range pins {
		if pin.Name == name && pin.Revision == revision {
			return nil
		}
	}
	pins = append(pins, Pin{Name: name, Revision: revision})
	sort.Slice(pins, func(i, j int) bool {
		if pins[i].Name == pins[j].Name {
			return pins[i].Revision < pins[j].Revision
		}
		return pins[i].Name < pins[j].Name
	})
	return p.savePinsLocked(pins)
}

// UnpinRevision menghapus pin.
func (p *LocalProvider) UnpinRevision(ctx context.Context, name, revision string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	pins, err := p.loadPinsLocked()
	if err != nil {
		return err
	}
	out := pins[:0]
	for _, pin := range pins {
		if !(pin.Name == name && pin.Revision == revision) {
			out = append(out, pin)
		}
	}
	return p.savePinsLocked(out)
}

// ListPins mengembalikan pin.
func (p *LocalProvider) ListPins(ctx context.Context) ([]Pin, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.loadPinsLocked()
}

func (p *LocalProvider) loadPinsLocked() ([]Pin, error) {
	b, err := os.ReadFile(p.pinsPath())
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("read pins: %w", err)
	}
	var pins []Pin
	if err := json.Unmarshal(b, &pins); err != nil {
		return nil, fmt.Errorf("decode pins: %w", err)
	}
	return pins, nil
}
func (p *LocalProvider) savePinsLocked(pins []Pin) error {
	if pins == nil {
		pins = []Pin{}
	}
	b, err := json.MarshalIndent(pins, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	tmp := p.pinsPath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return fmt.Errorf("write pins: %w", err)
	}
	return os.Rename(tmp, p.pinsPath())
}

// GCResult merangkum garbage collection.
type GCResult struct {
	Deleted []string `json:"deleted,omitempty"`
	Kept    []string `json:"kept,omitempty"`
}

// GarbageCollect menghapus direktori model yang tidak direferensikan oleh
// entry registry, pin, atau active revisions. Ini tidak menyentuh CAS blob.
func (p *LocalProvider) GarbageCollect(ctx context.Context, activeRevisions []string) (GCResult, error) {
	var res GCResult
	if err := checkContext(ctx); err != nil {
		return res, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	pins, err := p.loadPinsLocked()
	if err != nil {
		return res, err
	}
	keep := map[string]struct{}{}
	for _, e := range p.reg.Entries() {
		keep[e.Revision] = struct{}{}
		keep[e.Name] = struct{}{}
	}
	for _, pin := range pins {
		keep[pin.Revision] = struct{}{}
		keep[pin.Name] = struct{}{}
	}
	for _, r := range activeRevisions {
		keep[r] = struct{}{}
	}
	modelsDir := filepath.Join(p.root, "models")
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return res, nil
		}
		return res, err
	}
	for _, nameDir := range entries {
		if !nameDir.IsDir() {
			continue
		}
		revEntries, err := os.ReadDir(filepath.Join(modelsDir, nameDir.Name()))
		if err != nil {
			return res, err
		}
		for _, revDir := range revEntries {
			if !revDir.IsDir() {
				continue
			}
			rev := revDir.Name()
			full := filepath.Join("models", nameDir.Name(), rev)
			if _, pending := p.pendingImports[filepath.ToSlash(full)]; pending {
				// Import yang sudah di-rename tetapi Publish-nya belum
				// selesai tidak boleh di-GC sebagai yatim.
				res.Kept = append(res.Kept, full)
				continue
			}
			if _, ok := keep[rev]; ok || isReferencedByEntries(p.reg.Entries(), nameDir.Name(), rev) {
				res.Kept = append(res.Kept, full)
				continue
			}
			if err := os.RemoveAll(filepath.Join(modelsDir, nameDir.Name(), rev)); err != nil {
				return res, err
			}
			res.Deleted = append(res.Deleted, full)
		}
	}
	sort.Strings(res.Deleted)
	sort.Strings(res.Kept)
	return res, nil
}

func isReferencedByEntries(entries []Entry, name, revision string) bool {
	for _, e := range entries {
		if e.Name == name && e.Revision == revision {
			return true
		}
	}
	return false
}
