package platform

import "testing"

// TestSupportedMengembalikanHasilBenar memastikan Supported() benar untuk
// tingkat dukungan primary/compatibility dan salah untuk unsupported.
func TestSupportedMengembalikanHasilBenar(t *testing.T) {
	cases := []struct {
		target Target
		want   bool
	}{
		{Target{OS: "windows", Arch: "amd64"}, true}, // Primary
		{Target{OS: "linux", Arch: "amd64"}, true},   // Compatibility
		{Target{OS: "linux", Arch: "arm64"}, true},   // Compatibility
		{Target{OS: "darwin", Arch: "arm64"}, false}, // Unsupported
		{Target{OS: "darwin", Arch: "amd64"}, false}, // Unsupported
		{Target{OS: "", Arch: ""}, false},            // Unsupported
	}
	for _, tc := range cases {
		if got := tc.target.Supported(); got != tc.want {
			t.Fatalf("%+v: Supported = %v, want %v", tc.target, got, tc.want)
		}
	}
}

// TestSupportLevelStringSemuaKasus memastikan String() mencakup semua tingkat
// termasuk nilai default/invalid.
func TestSupportLevelStringSemuaKasus(t *testing.T) {
	cases := []struct {
		level SupportLevel
		want  string
	}{
		{Primary, "primary"},
		{Compatibility, "compatibility"},
		{Unsupported, "unsupported"},
		{SupportLevel(99), "unsupported"},
	}
	for _, tc := range cases {
		if got := tc.level.String(); got != tc.want {
			t.Fatalf("SupportLevel(%d).String = %q, want %q", tc.level, got, tc.want)
		}
	}
}
