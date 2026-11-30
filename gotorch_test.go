package gotorch

import (
	"regexp"
	"testing"
)

var semverPattern = regexp.MustCompile(`^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$`)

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
