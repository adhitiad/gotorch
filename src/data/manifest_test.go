package data

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func sampleManifest() DatasetManifest {
	return DatasetManifest{
		FormatVersion: ManifestFormatVersion,
		Name:          "demo-ds",
		Version:       "v1.0.0",
		Source:        ManifestSource{Kind: "local", URI: "file:///tmp/demo", Format: "jsonl", Encoding: "utf-8"},
		Splits:        []ManifestSplit{{Name: "train", ShardIDs: []string{"shard-000"}, RecordCount: 2}},
		SchemaName:    "instruction",
		SchemaVersion: 1,
		Encoding:      "utf-8",
		Compression:   "none",
		Shards: []ManifestShardLayout{{
			ID: "shard-000", Split: "train", Key: "train/part-000.jsonl", RecordCount: 2, SizeBytes: 20,
			Checksums: []ManifestChecksum{{Algorithm: "sha256", Value: strings.Repeat("a", 64)}},
		}},
		Checksums:  []ManifestChecksum{{Algorithm: "sha256", Value: strings.Repeat("b", 64)}},
		License:    ManifestLicense{Name: "CC-BY-4.0", SPDX: "CC-BY-4.0"},
		Provenance: ManifestProvenance{SourceSystem: "unit-test", Publisher: "gotorch", Revision: "r1"},
		Trust:      TrustPolicy{RequireProvenance: true, RequireChecksums: true, AllowedSourceKinds: []string{"local"}},
		Limits:     DatasetLimits{MaxCompressedBytes: 1024, MaxUncompressedBytes: 2048, MaxRecords: 100, MaxRecordBytes: 1024, MaxNestedDepth: 32},
		Privacy:    PrivacyRetentionPolicy{ContainsPersonalData: false, CacheAllowed: true, LogFields: "metadata", Retention: "30d"},
	}
}

func TestDatasetManifestValidate(t *testing.T) {
	m := sampleManifest()
	if err := m.Validate(); err != nil {
		t.Fatalf("valid manifest: %v", err)
	}
	if id := m.Identity(); id.Name != "demo-ds" || id.Version != "v1.0.0" {
		t.Fatalf("identity: %+v", id)
	}

	bad := []struct {
		name string
		mut  func(*DatasetManifest)
	}{
		{"format", func(m *DatasetManifest) { m.FormatVersion = 2 }},
		{"name", func(m *DatasetManifest) { m.Name = "../bad" }},
		{"version", func(m *DatasetManifest) { m.Version = "" }},
		{"source", func(m *DatasetManifest) { m.Source.Kind = "" }},
		{"dup shard", func(m *DatasetManifest) { m.Shards = append(m.Shards, m.Shards[0]) }},
		{"shard key traversal", func(m *DatasetManifest) { m.Shards[0].Key = "../x" }},
		{"unknown split shard", func(m *DatasetManifest) { m.Splits[0].ShardIDs = []string{"missing"} }},
		{"bad checksum", func(m *DatasetManifest) { m.Shards[0].Checksums[0].Value = "zz" }},
		{"negative size", func(m *DatasetManifest) { m.Shards[0].SizeBytes = -1 }},
		{"negative limit", func(m *DatasetManifest) { m.Limits.MaxRecords = -1 }},
		{"dup split", func(m *DatasetManifest) { m.Splits = append(m.Splits, m.Splits[0]) }},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			m := sampleManifest()
			tc.mut(&m)
			if err := m.Validate(); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}
}

func TestTrustPolicy(t *testing.T) {
	base := sampleManifest()
	base.Trust = TrustPolicy{RequireProvenance: true, RequireChecksums: true, AllowedSourceKinds: []string{"object-store"}, AllowedPublishers: []string{"gotorch"}}
	if err := base.Trust.Validate(base); err == nil {
		t.Fatal("expected source kind rejection")
	}
	base.Source.Kind = "object-store"
	if err := base.Trust.Validate(base); err != nil {
		t.Fatalf("expected allowed: %v", err)
	}

	noProv := sampleManifest()
	noProv.Provenance = ManifestProvenance{}
	noProv.Trust = TrustPolicy{RequireProvenance: true}
	if err := noProv.Validate(); err == nil {
		t.Fatal("expected provenance rejection")
	}
	noProv.Trust.AllowUnverified = true
	if err := noProv.Validate(); err != nil {
		t.Fatalf("allow unverified: %v", err)
	}

	noSum := sampleManifest()
	noSum.Checksums = nil
	noSum.Shards[0].Checksums = nil
	noSum.Trust = TrustPolicy{RequireChecksums: true}
	if err := noSum.Validate(); err == nil {
		t.Fatal("expected checksum rejection")
	}

	badPublisher := sampleManifest()
	badPublisher.Trust = TrustPolicy{AllowedPublishers: []string{"other"}}
	if err := badPublisher.Validate(); err == nil {
		t.Fatal("expected publisher rejection")
	}
}

func TestManifestLoadSaveAndReadLimit(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "demo.manifest.json")
	m := sampleManifest()
	if err := SaveManifest(path, m); err != nil {
		t.Fatalf("save: %v", err)
	}
	got, err := LoadManifest(path, 0)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	if got.Name != m.Name || got.Version != m.Version || len(got.Shards) != 1 {
		t.Fatalf("loaded: %+v", got)
	}
	if _, err := LoadManifest(path, 10); err == nil {
		t.Fatal("expected size limit error")
	}

	badPath := filepath.Join(dir, "bad.manifest.json")
	if err := os.WriteFile(badPath, []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadManifest(badPath, 0); err == nil {
		t.Fatal("expected json error")
	}
}

func TestVerifySHA256(t *testing.T) {
	payload := []byte("hello")
	sum := sha256.Sum256(payload)
	good := ManifestChecksum{Algorithm: "sha256", Value: hex.EncodeToString(sum[:])}
	if err := VerifySHA256(bytes.NewReader(payload), good, int64(len(payload))); err != nil {
		t.Fatalf("verify: %v", err)
	}
	if err := VerifySHA256(bytes.NewReader(payload), good, int64(len(payload)-1)); err == nil {
		t.Fatal("expected size limit error")
	}
	bad := good
	bad.Value = strings.Repeat("0", 64)
	if err := VerifySHA256(bytes.NewReader(payload), bad, 0); err == nil {
		t.Fatal("expected mismatch")
	}
	if err := VerifySHA256(bytes.NewReader(payload), ManifestChecksum{Algorithm: "md5", Value: strings.Repeat("0", 32)}, 0); err == nil {
		t.Fatal("expected algorithm error")
	}
}

func TestManifestCatalogAndResolver(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	catalog, err := NewLocalDatasetCatalog(root)
	if err != nil {
		t.Fatalf("new catalog: %v", err)
	}
	m := sampleManifest()
	if err := catalog.Put(ctx, m); err != nil {
		t.Fatalf("put: %v", err)
	}
	got, err := catalog.ResolveManifest(ctx, m.Name, m.Version)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got.Identity() != m.Identity() {
		t.Fatalf("identity mismatch: %+v", got.Identity())
	}
	list, err := catalog.ListManifests(ctx)
	if err != nil {
		t.Fatalf("list: %v", err)
	}
	if len(list) != 1 || list[0] != m.Identity() {
		t.Fatalf("list: %+v", list)
	}
	if _, err := catalog.ResolveManifest(ctx, "../bad", m.Version); err == nil {
		t.Fatal("expected bad name error")
	}

	// Object store resolver.
	store := &fakeObjectStore{objects: map[string]string{}}
	// Put manifest into fake store manually.
	// Reuse SaveManifest to temp then read.
	tmp := filepath.Join(root, "tmp.manifest.json")
	if err := SaveManifest(tmp, m); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(tmp)
	if err != nil {
		t.Fatal(err)
	}
	store.objects["datasets/demo-ds/v1.0.0.manifest.json"] = string(b)
	resolver := &ObjectStoreManifestResolver{Store: store, Prefix: "datasets"}
	resolved, err := resolver.ResolveManifest(ctx, m.Name, m.Version)
	if err != nil {
		t.Fatalf("resolve from object store: %v", err)
	}
	if resolved.Name != m.Name {
		t.Fatalf("resolved: %+v", resolved)
	}
	if _, err := resolver.ResolveManifest(ctx, "demo-ds", "../x"); err == nil {
		t.Fatal("expected bad version")
	}
}
