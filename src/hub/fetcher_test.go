package hub

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

type fakeSource struct {
	data              []byte
	checksum          Checksum
	modelCard         []byte
	totalOverride     int64
	offsets           []int64
	authValues        []string
	opens             int
	failOpenTransient int
	failReadAfter     int64
	readFailed        bool
	permanent         error
}

func checksumOf(data []byte) Checksum {
	sum := sha256.Sum256(data)
	return Checksum(hex.EncodeToString(sum[:]))
}

func (s *fakeSource) Open(_ context.Context, _ ArtifactRef, offset int64, auth AuthMaterial) (io.ReadCloser, SourceInfo, error) {
	s.opens++
	s.offsets = append(s.offsets, offset)
	if name, value := auth.Header(); name != "" {
		s.authValues = append(s.authValues, name+": "+value)
	}
	if s.failOpenTransient > 0 {
		s.failOpenTransient--
		return nil, SourceInfo{}, NewTransientError(errors.New("flaky open"))
	}
	if s.permanent != nil {
		return nil, SourceInfo{}, s.permanent
	}
	if offset < 0 || offset > int64(len(s.data)) {
		return nil, SourceInfo{}, errors.New("bad offset")
	}
	total := int64(len(s.data))
	if s.totalOverride > 0 {
		total = s.totalOverride
	}
	reader := &fakeReader{source: s, data: s.data[offset:]}
	return reader, SourceInfo{TotalBytes: total, Checksum: s.checksum, ModelCard: s.modelCard}, nil
}

type fakeReader struct {
	source *fakeSource
	data   []byte
	pos    int
}

func (r *fakeReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	if r.source.failReadAfter > 0 && !r.source.readFailed {
		remaining := r.source.failReadAfter - int64(r.pos)
		if remaining <= 0 {
			r.source.readFailed = true
			return 0, NewTransientError(errors.New("connection reset"))
		}
		if int64(len(p)) > remaining {
			p = p[:remaining]
		}
	}
	n := copy(p, r.data[r.pos:])
	r.pos += n
	return n, nil
}

func (r *fakeReader) Close() error { return nil }

func newHubTestRef(revision string) ArtifactRef {
	return ArtifactRef{Provider: "local", Model: "demo", Revision: RevisionID(revision)}
}

func newTestFetcher(t *testing.T, source Source, policy FetchPolicy) *Fetcher {
	t.Helper()
	fetcher, err := NewFetcher(source, nil, policy)
	if err != nil {
		t.Fatalf("NewFetcher: %v", err)
	}
	return fetcher
}

func smallPolicy() FetchPolicy {
	return FetchPolicy{MaxBytes: 1 << 20, MaxRetries: 3, RetryBackoff: 0, MaxCacheBytes: 1 << 20}
}

func TestFetchVerifiesAndCaches(t *testing.T) {
	data := []byte("hello hub artifact")
	source := &fakeSource{data: data, checksum: checksumOf(data), modelCard: []byte(`{"license":"Apache-2.0","name":"demo"}`)}
	fetcher := newTestFetcher(t, source, smallPolicy())
	cacheDir := t.TempDir()
	req := FetchRequest{Ref: newHubTestRef("r1"), CacheDir: cacheDir, ExpectedChecksum: checksumOf(data)}

	result, err := fetcher.Fetch(context.Background(), req)
	if err != nil {
		t.Fatalf("Fetch: %v", err)
	}
	if result.Checksum != string(checksumOf(data)) || result.Bytes != int64(len(data)) {
		t.Fatalf("result = %+v", result)
	}
	if result.License != "License: Apache-2.0" {
		t.Fatalf("license = %q", result.License)
	}
	if result.Resumed {
		t.Fatal("first fetch must not be marked resumed")
	}
	stored, err := os.ReadFile(result.Path)
	if err != nil || string(stored) != string(data) {
		t.Fatalf("stored artifact = %q, err %v", stored, err)
	}

	second, err := fetcher.Fetch(context.Background(), req)
	if err != nil {
		t.Fatalf("second Fetch: %v", err)
	}
	if second.Path != result.Path || second.Checksum != result.Checksum {
		t.Fatalf("cached result = %+v, want %+v", second, result)
	}
}

func TestFetchResumesPartialDownload(t *testing.T) {
	data := make([]byte, 100)
	for i := range data {
		data[i] = byte(i)
	}
	source := &fakeSource{data: data, checksum: checksumOf(data), failReadAfter: 40}
	fetcher := newTestFetcher(t, source, smallPolicy())
	result, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()})
	if err != nil {
		t.Fatalf("Fetch: %v", err)
	}
	if !result.Resumed {
		t.Fatal("retry after partial write must be marked resumed")
	}
	if len(source.offsets) < 2 || source.offsets[0] != 0 || source.offsets[1] != 40 {
		t.Fatalf("requested offsets = %v, want [0 40 ...]", source.offsets)
	}
	stored, err := os.ReadFile(result.Path)
	if err != nil || string(stored) != string(data) {
		t.Fatalf("stored artifact mismatch, err %v", err)
	}
}

func TestFetchRejectsChecksumMismatch(t *testing.T) {
	data := []byte("content")
	wrong := checksumOf([]byte("other"))
	source := &fakeSource{data: data, checksum: checksumOf(data)}
	fetcher := newTestFetcher(t, source, smallPolicy())
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{
		Ref: newHubTestRef("r1"), CacheDir: t.TempDir(), ExpectedChecksum: wrong,
	}); !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("declare mismatch error = %v, want ErrChecksumMismatch", err)
	}

	liar := &fakeSource{data: data, checksum: wrong}
	fetcher = newTestFetcher(t, liar, smallPolicy())
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{
		Ref: newHubTestRef("r1"), CacheDir: t.TempDir(), ExpectedChecksum: checksumOf(data),
	}); !errors.Is(err, ErrChecksumMismatch) {
		t.Fatalf("content mismatch error = %v, want ErrChecksumMismatch", err)
	}
}

func TestFetchRequiresChecksum(t *testing.T) {
	source := &fakeSource{data: []byte("x")}
	fetcher := newTestFetcher(t, source, smallPolicy())
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("missing checksum error = %v, want ErrInvalidArgument", err)
	}
}

func TestFetchRejectsMutableRevisionAndUnsafePath(t *testing.T) {
	source := &fakeSource{data: []byte("x"), checksum: checksumOf([]byte("x"))}
	fetcher := newTestFetcher(t, source, smallPolicy())
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{
		Ref: ArtifactRef{Provider: "local", Model: "demo", Revision: "latest"}, CacheDir: t.TempDir(),
	}); err == nil {
		t.Fatal("mutable revision was accepted")
	}
	for _, ref := range []ArtifactRef{
		{Provider: "..", Model: "demo", Revision: "r1"},
		{Provider: "local", Model: "..\\evil", Revision: "r1"},
		{Provider: "local", Model: "demo", Revision: "r\n1"},
	} {
		if _, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: ref, CacheDir: t.TempDir()}); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("unsafe ref %+v error = %v, want ErrInvalidArgument", ref, err)
		}
	}
}

func TestFetchEnforcesByteLimit(t *testing.T) {
	data := make([]byte, 64)
	source := &fakeSource{data: data, checksum: checksumOf(data)}
	policy := smallPolicy()
	policy.MaxBytes = 32
	fetcher := newTestFetcher(t, source, policy)
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("byte limit error = %v, want ErrResourceExhausted", err)
	}
}

func TestFetchBoundsRetries(t *testing.T) {
	source := &fakeSource{data: []byte("x"), checksum: checksumOf([]byte("x")), permanent: NewTransientError(errors.New("always down"))}
	policy := smallPolicy()
	policy.MaxRetries = 2
	fetcher := newTestFetcher(t, source, policy)
	_, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()})
	if err == nil || !strings.Contains(err.Error(), "after 3 attempts") {
		t.Fatalf("retry exhaustion error = %v", err)
	}
	if source.opens != 3 {
		t.Fatalf("source opened %d times, want 3 bounded attempts", source.opens)
	}
}

func TestFetchDoesNotRetryPermanentError(t *testing.T) {
	source := &fakeSource{permanent: errors.New("not found")}
	fetcher := newTestFetcher(t, source, smallPolicy())
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()}); err == nil {
		t.Fatal("permanent error was hidden")
	}
	if source.opens != 1 {
		t.Fatalf("permanent error opened source %d times, want 1", source.opens)
	}
}

type headerAuth struct {
	material AuthMaterial
	err      error
}

func (a headerAuth) Authorize(context.Context, ArtifactRef) (AuthMaterial, error) {
	return a.material, a.err
}

func TestFetchPassesAuthMaterialToAdapter(t *testing.T) {
	data := []byte("auth artifact")
	source := &fakeSource{data: data, checksum: checksumOf(data)}
	material, err := NewAuthMaterial("Bearer", "secret-token")
	if err != nil {
		t.Fatalf("NewAuthMaterial: %v", err)
	}
	fetcher, err := NewFetcher(source, headerAuth{material: material}, smallPolicy())
	if err != nil {
		t.Fatalf("NewFetcher: %v", err)
	}
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()}); err != nil {
		t.Fatalf("Fetch: %v", err)
	}
	if len(source.authValues) == 0 || source.authValues[0] != "Authorization: Bearer secret-token" {
		t.Fatalf("adapter saw auth %v", source.authValues)
	}
}

func TestFetchContextCancellation(t *testing.T) {
	source := &fakeSource{data: []byte("x"), checksum: checksumOf([]byte("x"))}
	fetcher := newTestFetcher(t, source, smallPolicy())
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := fetcher.Fetch(ctx, FetchRequest{Ref: newHubTestRef("r1"), CacheDir: t.TempDir()}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled fetch error = %v, want context.Canceled", err)
	}
}

func TestFetchEvictsOldCacheEntries(t *testing.T) {
	data := make([]byte, 50)
	for i := range data {
		data[i] = byte(i)
	}
	source := &fakeSource{data: data, checksum: checksumOf(data)}
	policy := FetchPolicy{MaxBytes: 64, MaxRetries: 0, MaxCacheBytes: 64}
	fetcher := newTestFetcher(t, source, policy)
	cacheDir := t.TempDir()

	first, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r1"), CacheDir: cacheDir})
	if err != nil {
		t.Fatalf("first Fetch: %v", err)
	}
	// Pastikan entri pertama lebih tua untuk eviction berbasis waktu modifikasi.
	old := time.Now().Add(-time.Hour)
	if err := os.Chtimes(first.Path, old, old); err != nil {
		t.Fatalf("Chtimes: %v", err)
	}
	if _, err := fetcher.Fetch(context.Background(), FetchRequest{Ref: newHubTestRef("r2"), CacheDir: cacheDir}); err != nil {
		t.Fatalf("second Fetch: %v", err)
	}
	if _, err := os.Stat(first.Path); !os.IsNotExist(err) {
		t.Fatalf("old cache entry was not evicted, stat err = %v", err)
	}
}

func TestFetcherPolicyValidation(t *testing.T) {
	if _, err := NewFetcher(nil, nil, smallPolicy()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil source error = %v", err)
	}
	for _, policy := range []FetchPolicy{
		{MaxBytes: 0, MaxCacheBytes: 1},
		{MaxBytes: 10, MaxCacheBytes: 5},
		{MaxBytes: 10, MaxCacheBytes: 10, MaxRetries: -1},
		{MaxBytes: 10, MaxCacheBytes: 10, RetryBackoff: -time.Second},
	} {
		if _, err := NewFetcher(&fakeSource{}, nil, policy); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("policy %+v error = %v, want ErrInvalidArgument", policy, err)
		}
	}
}
