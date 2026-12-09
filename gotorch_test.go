package gotorch

import (
	"os"
	"regexp"
	"strings"
	"testing"
)

var semverPattern = regexp.MustCompile(`^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$`)

// TestVersionMatchesVersionFile memastikan konstanta Version selalu sama
// dengan file VERSION, yang merupakan satu-satunya sumber kebenaran versi.
func TestVersionMatchesVersionFile(t *testing.T) {
	data, err := os.ReadFile("VERSION")
	if err != nil {
		t.Fatalf("membaca file VERSION: %v", err)
	}
	if got := strings.TrimSpace(string(data)); got != Version {
		t.Fatalf("gotorch.Version = %q, file VERSION = %q; samakan keduanya (VERSION adalah sumber kebenaran)", Version, got)
	}
}

func TestVersionIsDevelopmentVersion(t *testing.T) {
	if Version == "" {
		t.Fatal("Version must not be empty")
	}
}

func TestVersionIsSemVer(t *testing.T) {
	if !semverPattern.MatchString(Version) {
		t.Fatalf("Version %q is not valid SemVer", Version)
	}
}
