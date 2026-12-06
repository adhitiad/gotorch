package data

import (
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// FieldKind adalah jenis nilai yang diharapkan untuk satu field skema.
type FieldKind string

// Jenis field yang dikenal registry. Kosong pada FieldSpec dinormalisasi
// menjadi FieldKindAny saat registrasi.
const (
	FieldKindAny          FieldKind = "any"
	FieldKindString       FieldKind = "string"
	FieldKindInt64        FieldKind = "int64"
	FieldKindFloat64      FieldKind = "float64"
	FieldKindBool         FieldKind = "bool"
	FieldKindStringSlice  FieldKind = "string_slice"
	FieldKindInt64Slice   FieldKind = "int64_slice"
	FieldKindFloat64Slice FieldKind = "float64_slice"
)

// IsValid melaporkan apakah kind dikenal (termasuk any).
func (k FieldKind) IsValid() bool {
	switch k {
	case FieldKindAny, FieldKindString, FieldKindInt64, FieldKindFloat64, FieldKindBool,
		FieldKindStringSlice, FieldKindInt64Slice, FieldKindFloat64Slice:
		return true
	default:
		return false
	}
}

func kindAccepts(kind FieldKind, value any) bool {
	switch kind {
	case FieldKindAny:
		return true
	case FieldKindString:
		_, ok := value.(string)
		return ok
	case FieldKindInt64:
		_, ok := value.(int64)
		return ok
	case FieldKindFloat64:
		_, ok := value.(float64)
		return ok
	case FieldKindBool:
		_, ok := value.(bool)
		return ok
	case FieldKindStringSlice:
		_, ok := value.([]string)
		return ok
	case FieldKindInt64Slice:
		_, ok := value.([]int64)
		return ok
	case FieldKindFloat64Slice:
		_, ok := value.([]float64)
		return ok
	default:
		return false
	}
}

// FieldSpec mendeskripsikan satu field sampel dalam Schema.
type FieldSpec struct {
	Name     string
	Kind     FieldKind // "" berarti FieldKindAny
	Required bool
}

// Schema adalah definisi field berversi untuk satu jenis rekaman dataset.
type Schema struct {
	Name    string
	Version int
	Fields  []FieldSpec
}

// Validate memeriksa keberadaan (untuk field wajib) dan jenis nilai setiap
// field yang dideklarasikan pada sampel. Field di luar skema diabaikan.
func (s Schema) Validate(sample Sample) error {
	if strings.TrimSpace(s.Name) == "" {
		return fmt.Errorf("%w: schema name must not be empty", errs.ErrInvalidArgument)
	}
	if len(s.Fields) == 0 {
		return fmt.Errorf("%w: schema %q has no fields", errs.ErrInvalidArgument, s.Name)
	}
	for _, field := range s.Fields {
		value, ok := sample.Value(field.Name)
		if !ok || value == nil {
			if field.Required {
				return fmt.Errorf("%w: schema %q version %d missing required field %q", errs.ErrInvalidArgument, s.Name, s.Version, field.Name)
			}
			continue
		}
		kind := field.Kind
		if kind == "" {
			kind = FieldKindAny
		}
		if !kindAccepts(kind, value) {
			return fmt.Errorf("%w: schema %q version %d field %q want %s, got %T", errs.ErrInvalidArgument, s.Name, s.Version, field.Name, kind, value)
		}
	}
	return nil
}

func (s Schema) clone() Schema {
	fields := append([]FieldSpec(nil), s.Fields...)
	for i := range fields {
		if fields[i].Kind == "" {
			fields[i].Kind = FieldKindAny
		}
	}
	return Schema{Name: s.Name, Version: s.Version, Fields: fields}
}

// SchemaRegistry menyimpan skema dataset berversi menurut nama dan versi.
// Registry aman dipakai bersamaan; registrasi nama+versi yang sama ditolak.
type SchemaRegistry struct {
	mu      sync.RWMutex
	schemas map[string]map[int]Schema
}

// NewSchemaRegistry membentuk registry kosong.
func NewSchemaRegistry() *SchemaRegistry {
	return &SchemaRegistry{schemas: make(map[string]map[int]Schema)}
}

// Register menambahkan skema setelah validasi bentuknya. Nama skema harus
// non-kosong (setelah trim), versi >= 1, minimal satu field, nama field
// unik dan non-kosong, serta kind yang dikenal.
func (r *SchemaRegistry) Register(schema Schema) error {
	if r == nil {
		return fmt.Errorf("%w: nil schema registry", errs.ErrInvalidState)
	}
	if strings.TrimSpace(schema.Name) == "" {
		return fmt.Errorf("%w: schema name must not be empty", errs.ErrInvalidArgument)
	}
	if schema.Version < 1 {
		return fmt.Errorf("%w: schema %q version %d invalid", errs.ErrInvalidArgument, schema.Name, schema.Version)
	}
	if len(schema.Fields) == 0 {
		return fmt.Errorf("%w: schema %q has no fields", errs.ErrInvalidArgument, schema.Name)
	}
	seen := make(map[string]bool, len(schema.Fields))
	for _, field := range schema.Fields {
		if strings.TrimSpace(field.Name) == "" {
			return fmt.Errorf("%w: schema %q has empty field name", errs.ErrInvalidArgument, schema.Name)
		}
		if seen[field.Name] {
			return fmt.Errorf("%w: schema %q duplicate field %q", errs.ErrInvalidArgument, schema.Name, field.Name)
		}
		seen[field.Name] = true
		if field.Kind != "" && !field.Kind.IsValid() {
			return fmt.Errorf("%w: schema %q field %q unknown kind %q", errs.ErrInvalidArgument, schema.Name, field.Name, field.Kind)
		}
	}
	normalized := schema.clone()
	r.mu.Lock()
	defer r.mu.Unlock()
	byVersion, ok := r.schemas[normalized.Name]
	if !ok {
		byVersion = make(map[int]Schema)
		r.schemas[normalized.Name] = byVersion
	}
	if _, exists := byVersion[normalized.Version]; exists {
		return fmt.Errorf("%w: schema %q version %d already registered", errs.ErrInvalidState, normalized.Name, normalized.Version)
	}
	byVersion[normalized.Version] = normalized
	return nil
}

// Get mengembalikan salinan skema nama+versi tertentu.
func (r *SchemaRegistry) Get(name string, version int) (Schema, bool) {
	if r == nil {
		return Schema{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	byVersion, ok := r.schemas[name]
	if !ok {
		return Schema{}, false
	}
	schema, ok := byVersion[version]
	if !ok {
		return Schema{}, false
	}
	return schema.clone(), true
}

// Latest mengembalikan salinan skema dengan versi tertinggi untuk nama.
func (r *SchemaRegistry) Latest(name string) (Schema, bool) {
	if r == nil {
		return Schema{}, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	byVersion, ok := r.schemas[name]
	if !ok || len(byVersion) == 0 {
		return Schema{}, false
	}
	latest := 0
	for version := range byVersion {
		if version > latest {
			latest = version
		}
	}
	return byVersion[latest].clone(), true
}

// Names mengembalikan nama skema terdaftar secara terurut.
func (r *SchemaRegistry) Names() []string {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.schemas))
	for name := range r.schemas {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// DefaultSchemaRegistry membentuk registry berisi skema bawaan v1 yang
// sesuai dengan DatasetSchema yang sudah ada: instruction dan preference.
func DefaultSchemaRegistry() *SchemaRegistry {
	registry := NewSchemaRegistry()
	_ = registry.Register(Schema{
		Name:    string(SchemaInstruction),
		Version: 1,
		Fields: []FieldSpec{
			{Name: "instruction", Kind: FieldKindString, Required: true},
			{Name: "input", Kind: FieldKindString},
			{Name: "output", Kind: FieldKindString, Required: true},
		},
	})
	_ = registry.Register(Schema{
		Name:    string(SchemaPreference),
		Version: 1,
		Fields: []FieldSpec{
			{Name: "prompt", Kind: FieldKindString, Required: true},
			{Name: "chosen", Kind: FieldKindString, Required: true},
			{Name: "rejected", Kind: FieldKindString, Required: true},
		},
	})
	return registry
}
