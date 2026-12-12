package hub

import (
	"path/filepath"
	"testing"
)

// Regression sesi bug-hunt 2026-12-12 (R3): kunci lock direktori harus
// kanonik (path teks berbeda ke direktori sama berbagi kunci) dan entri
// lock harus dilepas sesudah pemakaian terakhir.
func TestFetcherDirKeyCanonicalAndLockCleanup(t *testing.T) {
	dir := t.TempDir()
	withSlash := dir + string(filepath.Separator)
	if fetcherDirKey(dir) != fetcherDirKey(withSlash) {
		t.Fatalf("kunci direktori tidak kanonik: %q vs %q", fetcherDirKey(dir), fetcherDirKey(withSlash))
	}
	unlock := lockFetcherDir(dir)
	key := fetcherDirKey(dir)
	fetcherDirLocksMu.Lock()
	_, ok := fetcherDirLocks[key]
	fetcherDirLocksMu.Unlock()
	if !ok {
		t.Fatal("entri lock harus ada selama terkunci")
	}
	unlock()
	fetcherDirLocksMu.Lock()
	_, ok = fetcherDirLocks[key]
	fetcherDirLocksMu.Unlock()
	if ok {
		t.Fatal("entri lock harus dilepas sesudah unlock terakhir")
	}
}
