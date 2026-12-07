package data

import (
	"errors"
	"fmt"
	"io"
	"reflect"
)

// CloseSampleValues menutup setiap nilai field sampel yang
// mengimplementasikan io.Closer (termasuk *tensor.Tensor), masing-masing
// tepat satu kali meskipun pointer yang sama muncul di beberapa field.
// Error dari setiap Close digabungkan dengan errors.Join dan diberi
// konteks nama field.
//
// Sampel di pipeline data bersifat borrowed secara default: nilai field
// TIDAK boleh ditutup oleh konsumen kecuali konsumen adalah pemiliknya
// (mis. transform/cache yang membuat nilai itu sendiri). Memanggil fungsi
// ini pada sampel pinjaman akan menutup nilai milik produsennya.
func CloseSampleValues(sample Sample) error {
	seen := make(map[string]bool)
	var combined error
	for _, name := range sample.Names() {
		value, _ := sample.Value(name)
		closer, ok := value.(io.Closer)
		if !ok || isNil(closer) {
			continue
		}
		key := closerIdentity(closer)
		if seen[key] {
			continue
		}
		seen[key] = true
		if err := closer.Close(); err != nil {
			combined = errors.Join(combined, fmt.Errorf("field %q: %w", name, err))
		}
	}
	return combined
}

// closerIdentity membuat kunci dedupe untuk nilai closer: tipe + alamat
// untuk jenis pointer-like, dan representasi nilai untuk lainnya (yang
// dalam praktiknya tidak mungkin io.Closer tanpa pointer).
func closerIdentity(closer io.Closer) string {
	reflected := reflect.ValueOf(closer)
	switch reflected.Kind() {
	case reflect.Pointer, reflect.Chan, reflect.Func, reflect.Map, reflect.Slice, reflect.UnsafePointer:
		return fmt.Sprintf("%T:%x", closer, reflected.Pointer())
	default:
		return fmt.Sprintf("%T:%v", closer, closer)
	}
}
