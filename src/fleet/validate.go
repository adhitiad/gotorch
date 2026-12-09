package fleet

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// validID memeriksa token identitas fleet. Charset sama dengan model ID
// gateway (huruf kecil, digit, titik, garis bawah, strip) agar identitas
// dapat dipetakan antar-lapisan tanpa translasi.
func validID(s string) bool {
	if s == "" || len(s) > maxIDLen {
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

// validRevisionToken memeriksa token revisi: versi semver, SHA commit,
// atau digest berprefiks seperti "sha256:ab12...".
func validRevisionToken(s string) bool {
	if s == "" || len(s) > maxRevisionTokenLen {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '.' || c == '_' || c == '-' || c == '+' || c == '@' || c == ':'
		if !ok {
			return false
		}
	}
	return true
}

// Validate memeriksa invarian satu revisi: komponen biner dan konfigurasi
// wajib ada dan legal, daftar model terbatas dan unik per model ID.
func (r Revision) Validate() error {
	if !validRevisionToken(r.BinaryVersion) {
		return fmt.Errorf("%w: invalid binary version %q", errs.ErrInvalidArgument, r.BinaryVersion)
	}
	if !validRevisionToken(r.ConfigRevision) {
		return fmt.Errorf("%w: invalid config revision %q", errs.ErrInvalidArgument, r.ConfigRevision)
	}
	if len(r.Models) > maxModelRefs {
		return fmt.Errorf("%w: model refs %d exceeds limit %d", errs.ErrInvalidArgument, len(r.Models), maxModelRefs)
	}
	seen := make(map[string]struct{}, len(r.Models))
	for _, m := range r.Models {
		if !validID(m.ModelID) {
			return fmt.Errorf("%w: invalid model id %q", errs.ErrInvalidArgument, m.ModelID)
		}
		if !validRevisionToken(m.Revision) {
			return fmt.Errorf("%w: invalid model revision %q", errs.ErrInvalidArgument, m.Revision)
		}
		if _, dup := seen[m.ModelID]; dup {
			return fmt.Errorf("%w: duplicate model id %q", errs.ErrInvalidArgument, m.ModelID)
		}
		seen[m.ModelID] = struct{}{}
	}
	return nil
}

// normalized mengembalikan salinan kanonis dengan Models terurut per
// ModelID. Dua revisi dengan isi sama tetapi urutan berbeda dinormalisasi
// menjadi bentuk yang sama.
func (r Revision) normalized() Revision {
	out := Revision{BinaryVersion: r.BinaryVersion, ConfigRevision: r.ConfigRevision}
	if len(r.Models) > 0 {
		out.Models = append([]ModelRef(nil), r.Models...)
		sort.Slice(out.Models, func(i, j int) bool { return out.Models[i].ModelID < out.Models[j].ModelID })
	}
	return out
}

func cloneRevision(r Revision) Revision {
	out := r
	if r.Models != nil {
		out.Models = append([]ModelRef(nil), r.Models...)
	}
	return out
}

// Equal melaporkan kedua revisi sama setelah normalisasi kanonis.
func (r Revision) Equal(other Revision) bool {
	a, b := r.normalized(), other.normalized()
	if a.BinaryVersion != b.BinaryVersion || a.ConfigRevision != b.ConfigRevision {
		return false
	}
	if len(a.Models) != len(b.Models) {
		return false
	}
	for i := range a.Models {
		if a.Models[i] != b.Models[i] {
			return false
		}
	}
	return true
}

// Validate memeriksa desired state: skema didukung, cluster dan generation
// sah, jumlah group terbatas dengan ID unik, replicas dalam batas.
func (d DesiredState) Validate() error {
	if d.SchemaVersion != SchemaVersion {
		return fmt.Errorf("%w: unsupported desired schema version %d", errs.ErrUnsupportedSerializationVersion, d.SchemaVersion)
	}
	if !validID(d.ClusterID) {
		return fmt.Errorf("%w: invalid cluster id %q", errs.ErrInvalidArgument, d.ClusterID)
	}
	if d.Generation == 0 {
		return fmt.Errorf("%w: desired generation must be positive", errs.ErrInvalidArgument)
	}
	if len(d.Groups) == 0 {
		return fmt.Errorf("%w: desired groups must not be empty", errs.ErrInvalidArgument)
	}
	if len(d.Groups) > maxGroups {
		return fmt.Errorf("%w: desired groups %d exceeds limit %d", errs.ErrInvalidArgument, len(d.Groups), maxGroups)
	}
	seen := make(map[string]struct{}, len(d.Groups))
	for _, g := range d.Groups {
		if !validID(g.GroupID) {
			return fmt.Errorf("%w: invalid group id %q", errs.ErrInvalidArgument, g.GroupID)
		}
		if _, dup := seen[g.GroupID]; dup {
			return fmt.Errorf("%w: duplicate group id %q", errs.ErrInvalidArgument, g.GroupID)
		}
		seen[g.GroupID] = struct{}{}
		if g.Replicas > maxReplicasPerGroup {
			return fmt.Errorf("%w: group %q replicas %d exceeds limit %d", errs.ErrInvalidArgument, g.GroupID, g.Replicas, maxReplicasPerGroup)
		}
		if err := g.Revision.Validate(); err != nil {
			return fmt.Errorf("group %q: %w", g.GroupID, err)
		}
	}
	return nil
}

// normalized mengembalikan salinan kanonis: group terurut per GroupID dan
// setiap revisi ternormalisasi.
func (d DesiredState) normalized() DesiredState {
	out := DesiredState{SchemaVersion: d.SchemaVersion, ClusterID: d.ClusterID, Generation: d.Generation}
	if len(d.Groups) > 0 {
		out.Groups = make([]DesiredGroup, len(d.Groups))
		for i, g := range d.Groups {
			out.Groups[i] = DesiredGroup{GroupID: g.GroupID, Replicas: g.Replicas, Revision: g.Revision.normalized()}
		}
		sort.Slice(out.Groups, func(i, j int) bool { return out.Groups[i].GroupID < out.Groups[j].GroupID })
	}
	return out
}

func cloneDesired(d DesiredState) DesiredState {
	out := d
	if d.Groups != nil {
		out.Groups = make([]DesiredGroup, len(d.Groups))
		for i, g := range d.Groups {
			out.Groups[i] = DesiredGroup{GroupID: g.GroupID, Replicas: g.Replicas, Revision: cloneRevision(g.Revision)}
		}
	}
	return out
}

// Digest mengembalikan SHA-256 hex atas JSON kanonis desired state.
// Dua desired state dengan urutan group/model berbeda tetapi isi sama
// memiliki digest sama.
func (d DesiredState) Digest() string {
	raw, err := json.Marshal(d.normalized())
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// Validate memeriksa observed state: skema didukung, identitas lengkap,
// lifecycle tertutup, sequence penerbit wajib positif (0 adalah laporan
// tanpa fencing dan ditolak).
func (o ObservedState) Validate() error {
	if o.SchemaVersion != SchemaVersion {
		return fmt.Errorf("%w: unsupported observed schema version %d", errs.ErrUnsupportedSerializationVersion, o.SchemaVersion)
	}
	if !validID(o.ClusterID) {
		return fmt.Errorf("%w: invalid cluster id %q", errs.ErrInvalidArgument, o.ClusterID)
	}
	if !validID(o.GroupID) {
		return fmt.Errorf("%w: invalid group id %q", errs.ErrInvalidArgument, o.GroupID)
	}
	if !validID(o.InstanceID) {
		return fmt.Errorf("%w: invalid instance id %q", errs.ErrInvalidArgument, o.InstanceID)
	}
	if o.Sequence == 0 {
		return fmt.Errorf("%w: observed sequence must be positive", errs.ErrInvalidArgument)
	}
	if err := o.Lifecycle.Validate(); err != nil {
		return err
	}
	if err := o.Revision.Validate(); err != nil {
		return fmt.Errorf("instance %q: %w", o.InstanceID, err)
	}
	return nil
}

// normalized mengembalikan salinan kanonis observed state.
func (o ObservedState) normalized() ObservedState {
	out := o
	out.Revision = o.Revision.normalized()
	return out
}

func cloneObserved(o ObservedState) ObservedState {
	out := o
	out.Revision = cloneRevision(o.Revision)
	return out
}

// Digest mengembalikan SHA-256 hex atas JSON kanonis observed state.
// Dipakai store untuk membedakan replay idempoten (isi sama) dari
// konflik sequence yang sama dengan isi berbeda.
func (o ObservedState) Digest() string {
	raw, err := json.Marshal(o.normalized())
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
