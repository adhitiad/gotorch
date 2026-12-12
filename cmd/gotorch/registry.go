package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/cli"
	"github.com/adhitiad/gotorch/src/registry"
)

type registryListData struct {
	Entries []registry.Entry `json:"entries"`
}

type registryVerifyData struct {
	Reports []registry.Report `json:"reports"`
}

type registryImportData struct {
	Added   int `json:"added"`
	Skipped int `json:"skipped"`
	Total   int `json:"total"`
}

type registryExportData struct {
	Out     string           `json:"out"`
	Entries []registry.Entry `json:"entries"`
}

type registryCachePutData struct {
	Name      string            `json:"name"`
	Addresses map[string]string `json:"addresses"`
}

type registryCacheVerifyData struct {
	Address  string `json:"address"`
	Verified bool   `json:"verified"`
}

func runRegistry(args []string) (any, cli.ErrorCode, error) {
	if len(args) == 0 {
		return nil, cli.CodeInvalidArgument, errors.New("registry requires a subcommand: list, verify, import, export, cache-put, cache-verify, or manifest-validate")
	}
	switch args[0] {
	case "list":
		return runRegistryList(args[1:])
	case "verify":
		return runRegistryVerify(args[1:])
	case "import":
		return runRegistryImport(args[1:])
	case "export":
		return runRegistryExport(args[1:])
	case "cache-put":
		return runRegistryCachePut(args[1:])
	case "cache-verify":
		return runRegistryCacheVerify(args[1:])
	case "manifest-validate":
		return runRegistryManifestValidate(args[1:])
	default:
		return nil, cli.CodeInvalidArgument, errors.New("unknown registry subcommand: " + args[0])
	}
}

func runRegistryList(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry list", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "registry metadata file")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("registry list takes no positional arguments")
	}
	reg, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryListData{Entries: reg.Entries()}, cli.CodeExecution, nil
}

func runRegistryVerify(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "registry metadata file")
	name := fs.String("name", "", "verify only this model name")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 {
		return nil, cli.CodeInvalidArgument, errors.New("registry verify takes no positional arguments")
	}
	reg, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	var reports []registry.Report
	if *name == "" {
		reports, err = registry.VerifyAll(reg, *path, registry.DefaultLimits())
	} else {
		var report registry.Report
		report, err = registry.Verify(reg, *name, *path, registry.DefaultLimits())
		if err == nil {
			reports = []registry.Report{report}
		}
	}
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryVerifyData{Reports: reports}, cli.CodeExecution, nil
}

func runRegistryImport(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry import", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "target registry metadata file")
	from := fs.String("from", "", "source registry metadata file")
	dedup := fs.Bool("dedup", true, "skip identical entries by content id")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 || *from == "" {
		return nil, cli.CodeInvalidArgument, errors.New("registry import requires --from and takes no positional arguments")
	}
	src, err := registry.ReadFile(*from, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	dst, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, cli.CodeExecution, err
		}
		dst = registry.NewRegistry()
	}
	added, skipped := 0, 0
	if *dedup {
		added, skipped, err = dst.MergeDedup(src)
	} else {
		err = dst.Merge(src)
		added = len(src.Entries())
	}
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	if err := registry.WriteFile(*path, dst, registry.DefaultLimits()); err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryImportData{Added: added, Skipped: skipped, Total: len(dst.Entries())}, cli.CodeExecution, nil
}

func runRegistryExport(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry export", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "source registry metadata file")
	out := fs.String("out", "", "output registry metadata file")
	name := fs.String("name", "", "export only this model name")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 || *out == "" {
		return nil, cli.CodeInvalidArgument, errors.New("registry export requires --out and takes no positional arguments")
	}
	src, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	dst := registry.NewRegistry()
	for _, entry := range src.Entries() {
		if *name != "" && entry.Name != *name {
			continue
		}
		if err := dst.Add(entry); err != nil {
			return nil, cli.CodeExecution, err
		}
	}
	if *name != "" && len(dst.Entries()) == 0 {
		return nil, cli.CodeExecution, fmt.Errorf("unknown model %q", *name)
	}
	if err := registry.WriteFile(*out, dst, registry.DefaultLimits()); err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryExportData{Out: *out, Entries: dst.Entries()}, cli.CodeExecution, nil
}

func runRegistryCachePut(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry cache-put", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("file", registry.DefaultFileName, "registry metadata file")
	name := fs.String("name", "", "model name")
	casDir := fs.String("cas", "", "CAS directory")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 || *name == "" || *casDir == "" {
		return nil, cli.CodeInvalidArgument, errors.New("registry cache-put requires --name and --cas")
	}
	reg, err := registry.ReadFile(*path, registry.DefaultLimits())
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	entry, ok := reg.Lookup(*name)
	if !ok {
		return nil, cli.CodeExecution, fmt.Errorf("unknown model %q", *name)
	}
	cas, err := registry.NewCAS(*casDir, registry.MaxCASBlobBytes)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	base := filepath.Dir(*path)
	absBase, err := filepath.Abs(base)
	if err != nil {
		return nil, cli.CodeExecution, fmt.Errorf("resolve registry directory: %w", err)
	}
	resolvedBase, err := filepath.EvalSymlinks(absBase)
	if err != nil {
		return nil, cli.CodeExecution, fmt.Errorf("resolve registry directory symlinks: %w", err)
	}
	// Kedua komponen jalur (direktori model dan berkas artefak)
	// wajib contained setelah symlink dievaluasi, sama seperti
	// jalur verify; tanpa ini symlink di dalam direktori model
	// diikuti keluar pohon model ke dalam CAS (regresi D5-4).
	modelDir, err := registry.ContainedPath(resolvedBase, entry.Directory)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	addresses := make(map[string]string, len(entry.Artifacts))
	for _, art := range entry.Artifacts {
		artifactPath, err := registry.ContainedPath(modelDir, art.Path)
		if err != nil {
			return nil, cli.CodeExecution, err
		}
		addr, _, err := cas.PutFile(artifactPath)
		if err != nil {
			return nil, cli.CodeExecution, err
		}
		addresses[art.Path] = string(addr)
	}
	return registryCachePutData{Name: entry.Name, Addresses: addresses}, cli.CodeExecution, nil
}

func runRegistryCacheVerify(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry cache-verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	casDir := fs.String("cas", "", "CAS directory")
	address := fs.String("address", "", "content address (sha256:<hex>)")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 || *casDir == "" || *address == "" {
		return nil, cli.CodeInvalidArgument, errors.New("registry cache-verify requires --cas and --address")
	}
	cas, err := registry.NewCAS(*casDir, registry.MaxCASBlobBytes)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	if err := cas.Verify(registry.ContentAddress(*address)); err != nil {
		return nil, cli.CodeExecution, err
	}
	return registryCacheVerifyData{Address: *address, Verified: true}, cli.CodeExecution, nil
}

func runRegistryManifestValidate(args []string) (any, cli.ErrorCode, error) {
	fs := flag.NewFlagSet("registry manifest-validate", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("manifest", "", "model manifest JSON file")
	if err := fs.Parse(args); err != nil {
		return nil, cli.CodeInvalidArgument, err
	}
	if fs.NArg() != 0 || *path == "" {
		return nil, cli.CodeInvalidArgument, errors.New("registry manifest-validate requires --manifest")
	}
	manifestFile, err := os.Open(*path)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	defer manifestFile.Close()
	data, err := io.ReadAll(io.LimitReader(manifestFile, registry.MaxManifestFileBytes+1))
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	m, err := registry.ParseModelManifest(data, registry.MaxManifestFileBytes)
	if err != nil {
		return nil, cli.CodeExecution, err
	}
	return m, cli.CodeExecution, nil
}
