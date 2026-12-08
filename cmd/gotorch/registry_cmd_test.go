package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/registry"
)

func TestRunRegistryImportExportCacheWorkflow(t *testing.T) {
	root := filepath.Dir(writeCLIModel(t))
	srcPath := writeCLIRegistry(t, root)
	// export
	out := filepath.Join(root, "export.json")
	code, stdout, stderr := execute("--format=json", "registry", "export", "--file="+srcPath, "--out="+out)
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, `"out"`) {
		t.Fatalf("export code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}
	// import into new target
	target := filepath.Join(root, "target.json")
	code, stdout, stderr = execute("--format=json", "registry", "import", "--file="+target, "--from="+out)
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, `"added":1`) {
		t.Fatalf("import code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}
	// import again dedup
	code, stdout, stderr = execute("--format=json", "registry", "import", "--file="+target, "--from="+out)
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, `"skipped":1`) {
		t.Fatalf("import dedup code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}

	// cache-put / cache-verify
	casDir := filepath.Join(root, "cas")
	code, stdout, stderr = execute("--format=json", "registry", "cache-put", "--file="+srcPath, "--name=llama-local", "--cas="+casDir)
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, `"addresses"`) {
		t.Fatalf("cache-put code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}
	entries, err := os.ReadDir(filepath.Join(casDir, "sha256"))
	if err != nil || len(entries) == 0 {
		t.Fatalf("cas entries err=%v entries=%v", err, entries)
	}
	sub := filepath.Join(casDir, "sha256", entries[0].Name())
	blobs, err := os.ReadDir(sub)
	if err != nil || len(blobs) == 0 {
		t.Fatalf("blobs err=%v", err)
	}
	addr := "sha256:" + blobs[0].Name()
	code, stdout, stderr = execute("--format=json", "registry", "cache-verify", "--cas="+casDir, "--address="+addr)
	if code != cli.ExitOK || stderr != "" || !strings.Contains(stdout, `"verified":true`) {
		t.Fatalf("cache-verify code=%d stderr=%q stdout=%s", code, stderr, stdout)
	}

	reg, err := registry.ReadFile(out, registry.DefaultLimits())
	if err != nil || len(reg.Entries()) != 1 {
		t.Fatalf("exported reg err=%v entries=%v", err, reg)
	}
	_ = target
}
