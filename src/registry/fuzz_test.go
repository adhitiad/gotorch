package registry

import "testing"

func fuzzRegistrySeed() []byte {
	return []byte(`{"schema_version":1,"entries":[]}`)
}

func FuzzParseRegistry(f *testing.F) {
	f.Add(fuzzRegistrySeed())
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if int64(len(data)) > DefaultLimits().FileMaxBytes {
			return
		}
		reg, err := Parse(data, DefaultLimits())
		if err != nil {
			return
		}
		if reg == nil {
			t.Fatal("Parse berhasil menghasilkan registry nil")
		}
		entries := reg.Entries()
		if len(entries) > MaxEntries {
			t.Fatalf("registry melebihi batas entri: %d", len(entries))
		}
		for _, entry := range entries {
			if err := entry.Validate(); err != nil {
				t.Fatalf("entry tervalidasi Parse namun gagal validasi ulang: %v", err)
			}
		}
	})
}
