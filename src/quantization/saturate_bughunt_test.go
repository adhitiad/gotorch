package quantization

import "testing"

// TestQuantizeSaturationDirection mempin bug-hunt D3: rasio di luar
// rentang int64 harus menjenuhkan ke batas yang benar, bukan
// berbalik tanda melalui konversi float->int tak terdefinisi.
func TestQuantizeSaturationDirection(t *testing.T) {
	cases := []struct {
		name string
		got  int8
		want int8
	}{
		{"int8 f32 +huge", quantizeFloat32(1e30, 1, 0), Int8Max},
		{"int8 f32 -huge", quantizeFloat32(-1e30, 1, 0), Int8Min},
		{"int8 f64 +huge", quantizeFloat64(1e30, 1, 0), Int8Max},
		{"int8 f64 -huge", quantizeFloat64(-1e30, 1, 0), Int8Min},
		{"int8 zp+100 huge", quantizeFloat32(1e30, 1, 100), Int8Max},
		{"int8 zp-100 huge", quantizeFloat32(-1e30, 1, -100), Int8Min},
		{"int4 f32 +huge", quantizeFloat32ToInt4Scalar(1e30, 1, 0), Int4Max},
		{"int4 f32 -huge", quantizeFloat32ToInt4Scalar(-1e30, 1, 0), Int4Min},
		{"int4 f64 +huge", quantizeFloat64ToInt4Scalar(1e30, 1, 0), Int4Max},
		{"int4 f64 -huge", quantizeFloat64ToInt4Scalar(-1e30, 1, 0), Int4Min},
		{"normal 12.4", quantizeFloat32(12.4, 1, 0), 12},
		{"normal -12.6", quantizeFloat32(-12.6, 1, 0), -13},
	}
	for _, c := range cases {
		if c.got != c.want {
			t.Fatalf("%s: got %d, want %d", c.name, c.got, c.want)
		}
	}
}
