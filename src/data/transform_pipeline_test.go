package data

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func sampleWithFields(t *testing.T, fields map[string]any) Sample {
	t.Helper()
	return mustSample(t, fields)
}

func TestWithDescriptorValidation(t *testing.T) {
	inner := TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) { return sample, nil })
	if _, err := WithDescriptor(nil, TransformDescriptor{Name: "x", Version: 1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("WithDescriptor(nil) = %v", err)
	}
	for _, bad := range []TransformDescriptor{{Name: "", Version: 1}, {Name: "x", Version: 0}} {
		if _, err := WithDescriptor(inner, bad); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("WithDescriptor(%+v) = %v, want ErrInvalidArgument", bad, err)
		}
	}
	wrapped, err := WithDescriptor(inner, TransformDescriptor{Name: "x", Version: 2, Deterministic: true})
	if err != nil {
		t.Fatalf("WithDescriptor: %v", err)
	}
	descriptor, ok := DescriptorOf(wrapped)
	if !ok || descriptor.Name != "x" || descriptor.Version != 2 || !descriptor.Deterministic {
		t.Fatalf("DescriptorOf = %+v, %v", descriptor, ok)
	}
	if _, ok := DescriptorOf(inner); ok {
		t.Fatal("DescriptorOf pada TransformFunc polos harus false")
	}
}

func TestTransformDescriptors(t *testing.T) {
	required, err := RequireFields("id")
	if err != nil {
		t.Fatalf("RequireFields: %v", err)
	}
	descriptor, ok := DescriptorOf(required)
	if !ok || descriptor.Name != "require-fields" || !descriptor.Deterministic {
		t.Fatalf("descriptor RequireFields = %+v, %v", descriptor, ok)
	}

	described := func(name string, version int, deterministic bool) Transform {
		wrapped, err := WithDescriptor(TransformFunc(func(ctx context.Context, s Sample) (Sample, error) {
			return s, nil
		}), TransformDescriptor{Name: name, Version: version, Deterministic: deterministic})
		if err != nil {
			t.Fatalf("WithDescriptor %s: %v", name, err)
		}
		return wrapped
	}

	chain, err := NewTransformChain(described("a", 1, true), described("b", 3, true))
	if err != nil {
		t.Fatalf("NewTransformChain: %v", err)
	}
	descriptor, ok = DescriptorOf(chain)
	if !ok || !descriptor.Deterministic || !strings.Contains(descriptor.Name, "a@1+b@3") {
		t.Fatalf("descriptor rantai = %+v, %v", descriptor, ok)
	}

	plain := TransformFunc(func(ctx context.Context, s Sample) (Sample, error) { return s, nil })
	mixed, err := NewTransformChain(described("a", 1, true), plain)
	if err != nil {
		t.Fatalf("NewTransformChain mixed: %v", err)
	}
	if _, ok := DescriptorOf(mixed); ok {
		t.Fatal("rantai dengan anggota tak berdeskriptor harus tidak berdeskriptor")
	}

	nonDet, err := NewTransformChain(described("a", 1, true), described("noise", 1, false))
	if err != nil {
		t.Fatalf("NewTransformChain non-det: %v", err)
	}
	descriptor, ok = DescriptorOf(nonDet)
	if !ok || descriptor.Deterministic {
		t.Fatalf("descriptor rantai non-det = %+v, %v", descriptor, ok)
	}

	empty, err := NewTransformChain()
	if err != nil {
		t.Fatalf("NewTransformChain kosong: %v", err)
	}
	if _, ok := DescriptorOf(empty); !ok {
		t.Fatal("rantai kosong harus berdeskriptor identitas")
	}
}

func TestTransformBatch(t *testing.T) {
	samples := make([]Sample, 8)
	for i := range samples {
		samples[i] = sampleWithFields(t, map[string]any{"id": int64(i)})
	}
	transform := TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) {
		if err := checkContext(ctx); err != nil {
			return Sample{}, err
		}
		fields := make(map[string]any)
		for _, name := range sample.Names() {
			value, _ := sample.Value(name)
			fields[name] = value
		}
		id, _ := sample.Value("id")
		fields["seen"] = id
		return NewSample(fields)
	})

	out, err := TransformBatch(context.Background(), samples, transform, 4)
	if err != nil {
		t.Fatalf("TransformBatch: %v", err)
	}
	if len(out) != 8 {
		t.Fatalf("hasil = %d sampel, want 8", len(out))
	}
	for i := range out {
		if value, _ := out[i].Value("id"); value != int64(i) {
			t.Fatalf("urutan hasil berubah pada %d: id=%v", i, value)
		}
		if _, ok := samples[i].Value("seen"); ok {
			t.Fatalf("sampel masukan %d termutasi", i)
		}
	}

	if _, err := TransformBatch(context.Background(), samples, transform, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("workers 0 = %v, want ErrInvalidArgument", err)
	}
	if _, err := TransformBatch(context.Background(), samples, transform, MaxTransformWorkers+1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("workers berlebihan = %v, want ErrInvalidArgument", err)
	}
	if _, err := TransformBatch(context.Background(), samples, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("transform nil = %v, want ErrInvalidArgument", err)
	}
	empty, err := TransformBatch(context.Background(), nil, transform, 2)
	if err != nil || len(empty) != 0 {
		t.Fatalf("sampel kosong = %v, %v", empty, err)
	}
}

func TestTransformBatchPanicAndCancel(t *testing.T) {
	samples := []Sample{
		sampleWithFields(t, map[string]any{"id": "0"}),
		sampleWithFields(t, map[string]any{"id": "1"}),
		sampleWithFields(t, map[string]any{"id": "2"}),
	}
	panicky := TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) {
		if value, _ := sample.Value("id"); value == "1" {
			panic("transform-boom")
		}
		return sample, nil
	})
	_, err := TransformBatch(context.Background(), samples, panicky, 2)
	if !errors.Is(err, errs.ErrInvalidState) || !strings.Contains(err.Error(), "transform-boom") {
		t.Fatalf("panic transform = %v, want ErrInvalidState dengan nilai panic", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	blocking := TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) {
		<-ctx.Done()
		return Sample{}, ctx.Err()
	})
	if _, err := TransformBatch(ctx, samples, blocking, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("TransformBatch ctx batal = %v, want context.Canceled", err)
	}
}

func TestCachedTransform(t *testing.T) {
	var calls atomic.Int32
	makeTransform := func(version int) Transform {
		wrapped, err := WithDescriptor(TransformFunc(func(ctx context.Context, sample Sample) (Sample, error) {
			calls.Add(1)
			value, _ := sample.Value("in")
			text, _ := value.(string)
			return NewSample(map[string]any{"out": strings.ToUpper(text)})
		}), TransformDescriptor{Name: "upper", Version: version, Deterministic: true})
		if err != nil {
			t.Fatalf("WithDescriptor: %v", err)
		}
		return wrapped
	}

	cache, err := NewBoundedMemoryCache[Sample](CacheOptions{MaxEntries: 16}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	defer cache.Close()

	cached, err := NewCachedTransform(makeTransform(1), cache)
	if err != nil {
		t.Fatalf("NewCachedTransform: %v", err)
	}
	input := sampleWithFields(t, map[string]any{"in": "abc"})
	for attempt := 0; attempt < 2; attempt++ {
		out, err := cached.Apply(context.Background(), input)
		if err != nil {
			t.Fatalf("Apply ke-%d: %v", attempt, err)
		}
		if value, _ := out.Value("out"); value != "ABC" {
			t.Fatalf("out = %v, want ABC", value)
		}
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("transform berjalan %d kali, want 1 (cache hit)", got)
	}

	other := sampleWithFields(t, map[string]any{"in": "xyz"})
	if _, err := cached.Apply(context.Background(), other); err != nil {
		t.Fatalf("Apply sampel lain: %v", err)
	}
	if got := calls.Load(); got != 2 {
		t.Fatalf("transform berjalan %d kali setelah sampel baru, want 2", got)
	}

	// Versi baru tidak boleh melayani hasil versi lama.
	cachedV2, err := NewCachedTransform(makeTransform(2), cache)
	if err != nil {
		t.Fatalf("NewCachedTransform v2: %v", err)
	}
	if _, err := cachedV2.Apply(context.Background(), input); err != nil {
		t.Fatalf("Apply v2: %v", err)
	}
	if got := calls.Load(); got != 3 {
		t.Fatalf("transform berjalan %d kali setelah bump versi, want 3 (tidak stale)", got)
	}

	plain := TransformFunc(func(ctx context.Context, s Sample) (Sample, error) { return s, nil })
	if _, err := NewCachedTransform(plain, cache); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("cache transform tak berdeskriptor = %v, want ErrInvalidArgument", err)
	}
	nonDet, err := WithDescriptor(plain, TransformDescriptor{Name: "noise", Version: 1, Deterministic: false})
	if err != nil {
		t.Fatalf("WithDescriptor non-det: %v", err)
	}
	if _, err := NewCachedTransform(nonDet, cache); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("cache transform non-deterministik = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewCachedTransform(makeTransform(1), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("cache nil = %v, want ErrInvalidArgument", err)
	}
}

func TestFingerprintSample(t *testing.T) {
	a := sampleWithFields(t, map[string]any{"name": "alpha", "id": int64(7), "tags": []string{"x", "y"}, "score": 1.5})
	b := sampleWithFields(t, map[string]any{"score": 1.5, "tags": []string{"x", "y"}, "id": int64(7), "name": "alpha"})
	fa, err := FingerprintSample(a)
	if err != nil {
		t.Fatalf("FingerprintSample: %v", err)
	}
	fb, err := FingerprintSample(b)
	if err != nil {
		t.Fatalf("FingerprintSample b: %v", err)
	}
	if fa != fb {
		t.Fatalf("fingerprint tidak stabil terhadap urutan konstruksi: %s vs %s", fa, fb)
	}
	if len(fa) != 64 {
		t.Fatalf("fingerprint bukan digest hex 64: %q", fa)
	}
	c := sampleWithFields(t, map[string]any{"name": "alpha", "id": int64(8), "tags": []string{"x", "y"}, "score": 1.5})
	fc, _ := FingerprintSample(c)
	if fc == fa {
		t.Fatal("fingerprint harus berbeda untuk nilai berbeda")
	}
	secret := sampleWithFields(t, map[string]any{"token": "super-secret-value"})
	fs, _ := FingerprintSample(secret)
	if strings.Contains(fs, "super-secret") {
		t.Fatalf("fingerprint membocorkan nilai: %s", fs)
	}
	bad := sampleWithFields(t, map[string]any{"weird": struct{}{}})
	if _, err := FingerprintSample(bad); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("tipe tak didukung = %v, want ErrInvalidArgument", err)
	}
}
