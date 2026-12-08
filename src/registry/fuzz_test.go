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

func FuzzParseModelManifest(f *testing.F) {
	f.Add([]byte(`{"schema_version":1,"model":{"name":"demo-model"},"revision":"rev1","artifacts":[{"name":"weights","path":"w.bin","digest":"sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd","size_bytes":1,"format":"bin"}],"architecture":{"name":"demo"},"status":"supported"}`))
	f.Add([]byte("{}"))
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := ParseModelManifest(data, MaxManifestFileBytes)
		if err != nil {
			return
		}
		if err := m.Validate(); err != nil {
			t.Fatalf("parsed manifest invalid: %v", err)
		}
	})
}

