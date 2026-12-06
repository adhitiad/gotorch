package data

import (
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestSchemaRegistryRegisterGetLatest(t *testing.T) {
	registry := NewSchemaRegistry()
	v1 := Schema{Name: "demo", Version: 1, Fields: []FieldSpec{{Name: "id", Kind: FieldKindInt64, Required: true}}}
	v2 := Schema{Name: "demo", Version: 2, Fields: []FieldSpec{
		{Name: "id", Kind: FieldKindInt64, Required: true},
		{Name: "label", Kind: FieldKindString},
	}}
	if err := registry.Register(v1); err != nil {
		t.Fatalf("Register v1: %v", err)
	}
	if err := registry.Register(v2); err != nil {
		t.Fatalf("Register v2: %v", err)
	}
	got, ok := registry.Get("demo", 1)
	if !ok || got.Version != 1 || len(got.Fields) != 1 {
		t.Fatalf("Get(demo,1) = %v, %v", got, ok)
	}
	latest, ok := registry.Latest("demo")
	if !ok || latest.Version != 2 {
		t.Fatalf("Latest(demo) = %v, %v", latest, ok)
	}
	if _, ok := registry.Get("demo", 99); ok {
		t.Fatal("Get versi tak dikenal harus miss")
	}
	// Mutasi hasil Get tidak boleh mengubah isi registry.
	got.Fields[0].Name = "mutated"
	again, _ := registry.Get("demo", 1)
	if again.Fields[0].Name != "id" {
		t.Fatalf("registry berubah oleh mutasi salinan: %v", again.Fields[0])
	}
	names := registry.Names()
	if len(names) != 1 || names[0] != "demo" {
		t.Fatalf("Names = %v", names)
	}
}

func TestSchemaRegistryValidation(t *testing.T) {
	registry := NewSchemaRegistry()
	valid := Schema{Name: "demo", Version: 1, Fields: []FieldSpec{{Name: "id", Required: true}}}
	if err := registry.Register(valid); err != nil {
		t.Fatalf("Register valid: %v", err)
	}
	cases := []struct {
		name   string
		schema Schema
	}{
		{name: "empty name", schema: Schema{Name: " ", Version: 1, Fields: []FieldSpec{{Name: "a"}}}},
		{name: "zero version", schema: Schema{Name: "demo", Version: 0, Fields: []FieldSpec{{Name: "a"}}}},
		{name: "no fields", schema: Schema{Name: "demo", Version: 2}},
		{name: "empty field name", schema: Schema{Name: "demo", Version: 2, Fields: []FieldSpec{{Name: ""}}}},
		{name: "duplicate field", schema: Schema{Name: "demo", Version: 2, Fields: []FieldSpec{{Name: "a"}, {Name: "a"}}}},
		{name: "unknown kind", schema: Schema{Name: "demo", Version: 2, Fields: []FieldSpec{{Name: "a", Kind: FieldKind("weird")}}}},
		{name: "duplicate name+version", schema: valid},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := registry.Register(tc.schema); err == nil {
				t.Fatalf("Register(%s) harus gagal", tc.name)
			}
		})
	}
	var nilRegistry *SchemaRegistry
	if err := nilRegistry.Register(valid); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Register pada registry nil = %v", err)
	}
	if _, ok := nilRegistry.Get("demo", 1); ok {
		t.Fatal("Get pada registry nil harus miss")
	}
}

func TestSchemaValidateKinds(t *testing.T) {
	schema := Schema{Name: "typed", Version: 1, Fields: []FieldSpec{
		{Name: "s", Kind: FieldKindString, Required: true},
		{Name: "i", Kind: FieldKindInt64},
		{Name: "f", Kind: FieldKindFloat64},
		{Name: "b", Kind: FieldKindBool},
		{Name: "ids", Kind: FieldKindInt64Slice},
		{Name: "anything"},
	}}
	good, err := NewSample(map[string]any{
		"s": "x", "i": int64(3), "f": 1.5, "b": true, "ids": []int64{1, 2}, "anything": []int{9},
		"extra": "diabaikan",
	})
	if err != nil {
		t.Fatalf("NewSample good: %v", err)
	}
	if err := schema.Validate(good); err != nil {
		t.Fatalf("Validate good: %v", err)
	}

	missing, _ := NewSample(map[string]any{"i": int64(1)})
	if err := schema.Validate(missing); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate missing required = %v, want ErrInvalidArgument", err)
	}
	wrongType, _ := NewSample(map[string]any{"s": int64(1)})
	if err := schema.Validate(wrongType); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate wrong type = %v, want ErrInvalidArgument", err)
	}
	var emptySchema Schema
	if err := emptySchema.Validate(good); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate skema kosong = %v", err)
	}
}

func TestDefaultSchemaRegistry(t *testing.T) {
	registry := DefaultSchemaRegistry()
	names := registry.Names()
	if len(names) != 2 || names[0] != string(SchemaInstruction) || names[1] != string(SchemaPreference) {
		t.Fatalf("Names default = %v", names)
	}
	instruction, ok := registry.Latest(string(SchemaInstruction))
	if !ok || instruction.Version != 1 {
		t.Fatalf("Latest instruction = %v, %v", instruction, ok)
	}
	sample, err := NewSample(map[string]any{"instruction": "do", "output": "done"})
	if err != nil {
		t.Fatalf("NewSample: %v", err)
	}
	if err := instruction.Validate(sample); err != nil {
		t.Fatalf("Validate instruction default: %v", err)
	}
}

func TestSchemaRegistryConcurrentAccess(t *testing.T) {
	registry := DefaultSchemaRegistry()
	var wg sync.WaitGroup
	for worker := 0; worker < 8; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			name := fmt.Sprintf("schema-%d", worker)
			schema := Schema{Name: name, Version: 1, Fields: []FieldSpec{{Name: "x", Kind: FieldKindAny}}}
			if err := registry.Register(schema); err != nil {
				t.Errorf("Register %s: %v", name, err)
				return
			}
			if _, ok := registry.Get(name, 1); !ok {
				t.Errorf("Get %s miss setelah Register", name)
			}
			_ = registry.Names()
		}(worker)
	}
	wg.Wait()
}
