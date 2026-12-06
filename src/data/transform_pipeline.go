package data

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// TransformDescriptor adalah identitas stabil sebuah transform: nama,
// versi, dan apakah hasilnya deterministik untuk input yang sama.
// Descriptor adalah syarat caching: hanya transform berdeskriptor valid
// dan deterministik yang boleh di-cache (lihat CachedTransform).
type TransformDescriptor struct {
	Name          string
	Version       int
	Deterministic bool
}

func (d TransformDescriptor) valid() bool {
	return strings.TrimSpace(d.Name) != "" && d.Version >= 1
}

// DescribedTransform adalah Transform yang membawa deskriptor stabil.
// TransformDescriptor mengembalikan ok=false bila deskriptor tidak tersedia
// atau tidak valid.
type DescribedTransform interface {
	Transform
	TransformDescriptor() (TransformDescriptor, bool)
}

type describedTransform struct {
	inner      Transform
	descriptor TransformDescriptor
}

func (t *describedTransform) Apply(ctx context.Context, sample Sample) (Sample, error) {
	return t.inner.Apply(ctx, sample)
}

func (t *describedTransform) TransformDescriptor() (TransformDescriptor, bool) {
	return t.descriptor, t.descriptor.valid()
}

// WithDescriptor membungkus transform dengan deskriptor stabil. Nama harus
// non-kosong dan versi >= 1.
func WithDescriptor(transform Transform, descriptor TransformDescriptor) (Transform, error) {
	if isNil(transform) {
		return nil, fmt.Errorf("%w: nil transform", errs.ErrInvalidArgument)
	}
	if !descriptor.valid() {
		return nil, fmt.Errorf("%w: invalid transform descriptor %+v", errs.ErrInvalidArgument, descriptor)
	}
	return &describedTransform{inner: transform, descriptor: descriptor}, nil
}

// DescriptorOf mengembalikan deskriptor valid dari sebuah transform, atau
// ok=false bila transform tidak berdeskriptor atau deskriptornya invalid.
func DescriptorOf(transform Transform) (TransformDescriptor, bool) {
	if isNil(transform) {
		return TransformDescriptor{}, false
	}
	described, ok := transform.(DescribedTransform)
	if !ok {
		return TransformDescriptor{}, false
	}
	descriptor, ok := described.TransformDescriptor()
	if !ok || !descriptor.valid() {
		return TransformDescriptor{}, false
	}
	return descriptor, true
}

// TransformDescriptor mengagregasi deskriptor rantai: nama komposit
// "nama@versi+..." (agar kunci cache berbeda antar komposisi), versi
// maksimum anggota, dan deterministik hanya bila semua anggota
// deterministik. Rantai kosong berdeskriptor identitas. Anggota tanpa
// deskriptor membuat rantai tidak berdeskriptor.
func (c *TransformChain) TransformDescriptor() (TransformDescriptor, bool) {
	if c == nil {
		return TransformDescriptor{}, false
	}
	if len(c.transforms) == 0 {
		return TransformDescriptor{Name: "transform-chain", Version: 1, Deterministic: true}, true
	}
	parts := make([]string, 0, len(c.transforms))
	maxVersion := 1
	deterministic := true
	for _, transform := range c.transforms {
		descriptor, ok := DescriptorOf(transform)
		if !ok {
			return TransformDescriptor{}, false
		}
		parts = append(parts, fmt.Sprintf("%s@%d", descriptor.Name, descriptor.Version))
		if descriptor.Version > maxVersion {
			maxVersion = descriptor.Version
		}
		if !descriptor.Deterministic {
			deterministic = false
		}
	}
	return TransformDescriptor{
		Name:          "transform-chain(" + strings.Join(parts, "+") + ")",
		Version:       maxVersion,
		Deterministic: deterministic,
	}, true
}

// MaxTransformWorkers membatasi konkurensi TransformBatch.
const MaxTransformWorkers = 64

// TransformBatch menerapkan satu transform ke banyak sampel dengan
// konkurensi terbatas [1, MaxTransformWorkers]. Urutan hasil selalu sama
// dengan urutan input apa pun jumlah worker. Masukan tidak dimutasi
// (transform menerima salinan). Kesalahan pertama membatalkan pekerjaan
// lain lewat context turunan; panic transform dikonversi menjadi error
// ErrInvalidState dengan nilai panic dipertahankan.
func TransformBatch(ctx context.Context, samples []Sample, transform Transform, workers int) ([]Sample, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if isNil(transform) {
		return nil, fmt.Errorf("%w: nil transform", errs.ErrInvalidArgument)
	}
	if workers < 1 || workers > MaxTransformWorkers {
		return nil, fmt.Errorf("%w: transform workers %d outside [1,%d]", errs.ErrInvalidArgument, workers, MaxTransformWorkers)
	}
	out := make([]Sample, len(samples))
	if len(samples) == 0 {
		return out, nil
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup
	var once sync.Once
	var firstErr error
	fail := func(err error) {
		once.Do(func() {
			firstErr = err
			cancel()
		})
	}
	jobs := make(chan int, workers)
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for index := range jobs {
				if runCtx.Err() != nil {
					return
				}
				result, err := applyTransformSafely(runCtx, transform, samples[index].Clone())
				if err != nil {
					fail(err)
					return
				}
				out[index] = result
			}
		}()
	}
feed:
	for index := range samples {
		select {
		case jobs <- index:
		case <-runCtx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	if runCtx.Err() != nil {
		return nil, runCtx.Err()
	}
	return out, nil
}

func applyTransformSafely(ctx context.Context, transform Transform, sample Sample) (result Sample, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			result = Sample{}
			err = fmt.Errorf("%w: transform panic: %v", errs.ErrInvalidState, recovered)
		}
	}()
	return transform.Apply(ctx, sample)
}

// CachedTransform membungkus transform deterministik berdeskriptor dengan
// cache hasil per sampel. Kunci cache adalah SHA-256 atas deskriptor
// (nama+versi) dan fingerprint isi sampel, sehingga perubahan versi
// transform atau isi sampel menghasilkan kunci berbeda — cache tidak
// pernah melayani hasil dari versi transform lain atau sampel lain.
// Transform tanpa deskriptor valid atau non-deterministik ditolak di
// konstruksi karena tidak memiliki identitas stabil untuk di-cache.
type CachedTransform struct {
	inner      Transform
	descriptor TransformDescriptor
	cache      Cache[Sample]
}

var _ DescribedTransform = (*CachedTransform)(nil)

// NewCachedTransform membentuk CachedTransform di atas cache yang diberikan.
func NewCachedTransform(transform Transform, cache Cache[Sample]) (*CachedTransform, error) {
	if isNil(transform) {
		return nil, fmt.Errorf("%w: nil transform", errs.ErrInvalidArgument)
	}
	if isNil(cache) {
		return nil, fmt.Errorf("%w: nil sample cache", errs.ErrInvalidArgument)
	}
	descriptor, ok := DescriptorOf(transform)
	if !ok {
		return nil, fmt.Errorf("%w: transform lacks a valid descriptor; caching requires stable name and version", errs.ErrInvalidArgument)
	}
	if !descriptor.Deterministic {
		return nil, fmt.Errorf("%w: transform %q version %d is not deterministic and cannot be cached", errs.ErrInvalidArgument, descriptor.Name, descriptor.Version)
	}
	return &CachedTransform{inner: transform, descriptor: descriptor, cache: cache}, nil
}

// TransformDescriptor mengembalikan deskriptor transform yang dibungkus.
func (c *CachedTransform) TransformDescriptor() (TransformDescriptor, bool) {
	if c == nil {
		return TransformDescriptor{}, false
	}
	return c.descriptor, true
}

// Apply mengembalikan salinan hasil transform: dari cache bila kunci
// (deskriptor+fingerprint sampel) ditemukan, atau dari transformasi baru
// yang kemudian disimpan. Error cache diteruskan apa adanya.
func (c *CachedTransform) Apply(ctx context.Context, sample Sample) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if c == nil {
		return Sample{}, fmt.Errorf("%w: nil cached transform", errs.ErrInvalidState)
	}
	key, err := transformCacheKey(c.descriptor, sample)
	if err != nil {
		return Sample{}, err
	}
	if cached, found, err := c.cache.Get(ctx, key); err != nil {
		return Sample{}, err
	} else if found {
		return cached.Clone(), nil
	}
	result, err := c.inner.Apply(ctx, sample.Clone())
	if err != nil {
		return Sample{}, err
	}
	if err := c.cache.Put(ctx, key, result.Clone()); err != nil {
		return Sample{}, err
	}
	return result, nil
}

func transformCacheKey(descriptor TransformDescriptor, sample Sample) (string, error) {
	fingerprint, err := FingerprintSample(sample)
	if err != nil {
		return "", err
	}
	hash := sha256.New()
	_, _ = fmt.Fprintf(hash, "%s\x00%d\x00%s", descriptor.Name, descriptor.Version, fingerprint)
	return hex.EncodeToString(hash.Sum(nil)), nil
}
