package hub

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// ErrChecksumMismatch dilaporkan saat isi artifact tidak cocok dengan digest
// yang diharapkan. Digest membuktikan integritas, bukan autentikasi.
var ErrChecksumMismatch = errors.New("hub: artifact checksum mismatch")

// FetchPolicy membatasi satu fetch provider-neutral.
type FetchPolicy struct {
	// MaxBytes adalah batas ukuran artifact setelah dekode.
	MaxBytes int64
	// MaxRetries adalah jumlah percobaan ulang setelah percobaan pertama
	// untuk kegagalan sementara.
	MaxRetries int
	// RetryBackoff adalah jeda dasar dengan backoff linear; 0 berarti tanpa jeda.
	RetryBackoff time.Duration
	// MaxCacheBytes adalah anggaran total cache artifact final.
	MaxCacheBytes int64
}

// DefaultFetchPolicy mengembalikan kebijakan konservatif.
func DefaultFetchPolicy() FetchPolicy {
	return FetchPolicy{MaxBytes: 1 << 30, MaxRetries: 3, RetryBackoff: 100 * time.Millisecond, MaxCacheBytes: 4 << 30}
}

// Validate memeriksa konsistensi kebijakan.
func (p FetchPolicy) Validate() error {
	if p.MaxBytes <= 0 || p.MaxCacheBytes <= 0 {
		return fmt.Errorf("%w: fetch size limits must be positive", errs.ErrInvalidArgument)
	}
	if p.MaxBytes > p.MaxCacheBytes {
		return fmt.Errorf("%w: fetch byte limit must not exceed the cache budget", errs.ErrInvalidArgument)
	}
	if p.MaxRetries < 0 || p.MaxRetries > 100 {
		return fmt.Errorf("%w: fetch retries must be in [0,100]", errs.ErrInvalidArgument)
	}
	if p.RetryBackoff < 0 {
		return fmt.Errorf("%w: fetch retry backoff must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// Fetcher mengorkestrasi satu fetch: pinning revisi, auth adapter, resume,
// verifikasi checksum, retry terikat, dan cache disk. Transport tetap milik
// adapter Source; Fetcher tidak membuka jaringan sendiri.
type Fetcher struct {
	Source   Source
	Auth     AuthAdapter
	Policy   FetchPolicy
	Progress ProgressSink

	// fetcherDirLocks menserialkan Fetch lintas-instance untuk direktori
	// cache+ref yang sama: mu per-instance tidak cukup karena dua
	// Fetcher berbeda dengan CacheDir sama berbagi path
	// artifact.partial/artifact.bin yang sama.
}

type fetcherDirLock struct {
	mu   sync.Mutex
	refs int
}

var (
	fetcherDirLocksMu sync.Mutex
	fetcherDirLocks   = make(map[string]*fetcherDirLock)
)

// fetcherDirKey menormalisasi path direktori cache menjadi kunci lock
// kanonik: symlink diselesaikan dan (di Windows) kapitalisasi
// disamakan, sehingga path teks berbeda yang menunjuk direktori sama
// berbagi satu lock.
func fetcherDirKey(dir string) string {
	key := dir
	if resolved, err := filepath.EvalSymlinks(dir); err == nil {
		key = resolved
	}
	if runtime.GOOS == "windows" {
		key = strings.ToLower(key)
	}
	return key
}

func lockFetcherDir(dir string) func() {
	key := fetcherDirKey(dir)
	fetcherDirLocksMu.Lock()
	entry, ok := fetcherDirLocks[key]
	if !ok {
		entry = &fetcherDirLock{}
		fetcherDirLocks[key] = entry
	}
	entry.refs++
	fetcherDirLocksMu.Unlock()

	entry.mu.Lock()
	return func() {
		entry.mu.Unlock()
		fetcherDirLocksMu.Lock()
		entry.refs--
		if entry.refs == 0 {
			delete(fetcherDirLocks, key)
		}
		fetcherDirLocksMu.Unlock()
	}
}

// NewFetcher membuat Fetcher dan memvalidasi kebijakan.
func NewFetcher(source Source, auth AuthAdapter, policy FetchPolicy) (*Fetcher, error) {
	if source == nil {
		return nil, fmt.Errorf("%w: hub source is required", errs.ErrInvalidArgument)
	}
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	return &Fetcher{Source: source, Auth: auth, Policy: policy}, nil
}

// Fetch mengunduh satu revisi terpin ke cache dan hanya melaporkan sukses
// setelah digest terverifikasi. Revisi mutable ditolak oleh ArtifactRef.
func (f *Fetcher) Fetch(ctx context.Context, req FetchRequest) (FetchResult, error) {
	if ctx == nil {
		return FetchResult{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if f == nil || f.Source == nil {
		return FetchResult{}, fmt.Errorf("%w: nil hub fetcher or source", errs.ErrInvalidArgument)
	}
	if err := f.Policy.Validate(); err != nil {
		return FetchResult{}, err
	}
	if err := req.Ref.Validate(); err != nil {
		return FetchResult{}, err
	}
	if err := req.ExpectedChecksum.Validate(); err != nil {
		return FetchResult{}, err
	}
	if req.MaxBytes < 0 {
		return FetchResult{}, fmt.Errorf("%w: fetch byte limit must not be negative", errs.ErrInvalidArgument)
	}
	maxBytes := f.Policy.MaxBytes
	if req.MaxBytes > 0 && req.MaxBytes < maxBytes {
		maxBytes = req.MaxBytes
	}
	dir, err := cacheRevisionDir(req.CacheDir, req.Ref)
	if err != nil {
		return FetchResult{}, err
	}
	unlockDir := lockFetcherDir(dir)
	defer unlockDir()
	auth, err := f.authorize(ctx, req.Ref)
	if err != nil {
		return FetchResult{}, err
	}

	expected := req.ExpectedChecksum
	finalPath := dir + string(os.PathSeparator) + cacheArtifactFile
	partialPath := dir + string(os.PathSeparator) + cachePartialFile
	if info, statErr := os.Stat(partialPath); statErr == nil && info.Size() > maxBytes {
		if err := os.Remove(partialPath); err != nil && !os.IsNotExist(err) {
			return FetchResult{}, fmt.Errorf("reset oversized hub cache partial: %w", err)
		}
	}

	var lastErr error
	license := ""
	for attempt := 0; attempt <= f.Policy.MaxRetries; attempt++ {
		if err := ctx.Err(); err != nil {
			return FetchResult{}, err
		}
		if attempt > 0 {
			if err := sleepRetry(ctx, time.Duration(attempt)*f.Policy.RetryBackoff); err != nil {
				return FetchResult{}, err
			}
		}
		result, retry, err := f.attempt(ctx, req.Ref, auth, expected, maxBytes, req.CacheDir, finalPath, partialPath, &license)
		if err == nil {
			return result, nil
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			return FetchResult{}, ctxErr
		}
		lastErr = err
		if !retry {
			return FetchResult{}, err
		}
	}
	return FetchResult{}, fmt.Errorf("hub fetch failed after %d attempts: %w", f.Policy.MaxRetries+1, lastErr)
}

func (f *Fetcher) authorize(ctx context.Context, ref ArtifactRef) (AuthMaterial, error) {
	if f.Auth == nil {
		return AuthMaterial{}, nil
	}
	material, err := f.Auth.Authorize(ctx, ref)
	if err != nil {
		return AuthMaterial{}, fmt.Errorf("hub auth adapter: %w", err)
	}
	if !material.Empty() {
		if err := validateToken(material.token); err != nil {
			return AuthMaterial{}, err
		}
	}
	return material, nil
}

func (f *Fetcher) attempt(
	ctx context.Context,
	ref ArtifactRef,
	auth AuthMaterial,
	expected Checksum,
	maxBytes int64,
	cacheDir, finalPath, partialPath string,
	license *string,
) (FetchResult, bool, error) {
	partialSize, err := fileSize(partialPath)
	if err != nil {
		return FetchResult{}, false, err
	}
	offset := partialSize
	resumed := offset > 0

	body, info, err := f.Source.Open(ctx, ref, offset, auth)
	if err != nil {
		return FetchResult{}, IsTransient(err), err
	}
	closed := false
	closeBody := func() error {
		if closed {
			return nil
		}
		closed = true
		return body.Close()
	}
	defer func() { _ = closeBody() }()

	if info.TotalBytes < 0 {
		return FetchResult{}, false, fmt.Errorf("%w: source reported negative size", errs.ErrInvalidSerialization)
	}
	if info.TotalBytes > maxBytes {
		return FetchResult{}, false, fmt.Errorf("%w: artifact is %d bytes, limit %d", errs.ErrResourceExhausted, info.TotalBytes, maxBytes)
	}
	if len(info.ModelCard) > 0 {
		card, err := ParseModelCard(info.ModelCard, DefaultModelCardLimits())
		if err != nil {
			return FetchResult{}, false, err
		}
		*license = card.LicenseDisplay()
	}
	if expected == "" {
		expected = info.Checksum
	} else if info.Checksum != "" && info.Checksum != expected {
		return FetchResult{}, false, fmt.Errorf("%w: source declares %s, request expects %s", ErrChecksumMismatch, info.Checksum, expected)
	}
	if expected == "" {
		return FetchResult{}, false, fmt.Errorf("%w: artifact checksum is required from the request or source", errs.ErrInvalidArgument)
	}

	if cached, ok, err := cachedArtifact(finalPath, expected, maxBytes, ref, license); err != nil {
		return FetchResult{}, false, err
	} else if ok {
		return cached, false, closeBody()
	}

	if info.TotalBytes > 0 && offset > info.TotalBytes {
		if err := os.Remove(partialPath); err != nil && !os.IsNotExist(err) {
			return FetchResult{}, false, fmt.Errorf("reset hub cache partial: %w", err)
		}
		return FetchResult{}, true, fmt.Errorf("%w: partial cache is larger than the source", errs.ErrInvalidState)
	}
	if info.TotalBytes > 0 && offset == info.TotalBytes {
		// Data parsial sudah lengkap; verifikasi dan finalisasi tanpa menulis.
	} else {
		if err := f.download(ctx, body, partialPath, offset, maxBytes, info.TotalBytes); err != nil {
			return FetchResult{}, IsTransient(err), err
		}
	}
	if err := closeBody(); err != nil {
		return FetchResult{}, true, err
	}
	digest, size, err := hashFile(partialPath, maxBytes)
	if err != nil {
		return FetchResult{}, false, err
	}
	if digest != expected {
		_ = os.Remove(partialPath)
		return FetchResult{}, false, fmt.Errorf("%w: downloaded %s, want %s", ErrChecksumMismatch, digest, expected)
	}
	if err := enforceCacheBudget(cacheDir, size, f.Policy.MaxCacheBytes); err != nil {
		return FetchResult{}, false, err
	}
	if err := os.Remove(finalPath); err != nil && !os.IsNotExist(err) {
		return FetchResult{}, false, fmt.Errorf("replace hub cache artifact: %w", err)
	}
	if err := os.Rename(partialPath, finalPath); err != nil {
		return FetchResult{}, false, fmt.Errorf("commit hub cache artifact: %w", err)
	}
	return FetchResult{Ref: ref, Path: finalPath, Checksum: string(expected), Bytes: size, Resumed: resumed, License: *license}, false, nil
}

func (f *Fetcher) download(ctx context.Context, body io.Reader, partialPath string, offset, maxBytes, total int64) error {
	file, err := os.OpenFile(partialPath, os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("open hub cache partial: %w", err)
	}
	defer file.Close()
	if _, err := file.Seek(offset, io.SeekStart); err != nil {
		return fmt.Errorf("seek hub cache partial: %w", err)
	}
	remaining := maxBytes - offset
	// +1 menghindari overflow saat remaining == math.MaxInt64
	// (LimitReader negatif membaca nol byte).
	readLimit := remaining
	if readLimit < math.MaxInt64 {
		readLimit++
	}
	written, copyErr := io.Copy(file, io.LimitReader(body, readLimit))
	if written > remaining {
		_ = os.Remove(partialPath)
		return fmt.Errorf("%w: artifact exceeds the %d byte limit", errs.ErrResourceExhausted, maxBytes)
	}
	if f.Progress != nil {
		f.Progress(offset+written, total)
	}
	if copyErr != nil {
		return copyErr
	}
	if err := file.Sync(); err != nil {
		return fmt.Errorf("sync hub cache partial: %w", err)
	}
	if total > 0 && offset+written != total {
		return NewTransientError(fmt.Errorf("%w: received %d of %d bytes", errs.ErrInvalidSerialization, offset+written, total))
	}
	return nil
}

func cachedArtifact(path string, expected Checksum, maxBytes int64, ref ArtifactRef, license *string) (FetchResult, bool, error) {
	size, err := fileSize(path)
	if err != nil || size == 0 {
		return FetchResult{}, false, nil
	}
	digest, size, err := hashFile(path, maxBytes)
	if err != nil {
		return FetchResult{}, false, err
	}
	if digest != expected {
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			return FetchResult{}, false, fmt.Errorf("remove mismatched hub cache artifact: %w", err)
		}
		return FetchResult{}, false, nil
	}
	return FetchResult{Ref: ref, Path: path, Checksum: string(expected), Bytes: size, License: *license}, true, nil
}

func fileSize(path string) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return 0, nil
		}
		return 0, fmt.Errorf("stat hub cache file: %w", err)
	}
	if !info.Mode().IsRegular() {
		return 0, fmt.Errorf("%w: hub cache entry is not a regular file", errs.ErrInvalidArgument)
	}
	return info.Size(), nil
}

func hashFile(path string, maxBytes int64) (Checksum, int64, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", 0, fmt.Errorf("open hub cache file: %w", err)
	}
	defer file.Close()
	hasher := sha256.New()
	readLimit := maxBytes
	if readLimit < math.MaxInt64 {
		readLimit++
	}
	written, err := io.Copy(hasher, io.LimitReader(file, readLimit))
	if err != nil {
		return "", 0, fmt.Errorf("hash hub cache file: %w", err)
	}
	if written > maxBytes {
		return "", 0, fmt.Errorf("%w: cached artifact exceeds the %d byte limit", errs.ErrResourceExhausted, maxBytes)
	}
	return Checksum(hex.EncodeToString(hasher.Sum(nil))), written, nil
}

func sleepRetry(ctx context.Context, delay time.Duration) error {
	if delay <= 0 {
		return nil
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}
