package compute

import (
	"reflect"
	"unsafe"

	"github.com/adhitiad/gotorch/src/storage"
)

// File ini menyediakan fast-path akses byte langsung untuk storage yang
// mengimplementasikan storage.DirectAccess (heap storage). Kontraknya
// setara dengan jalur ReadAt/WriteAt, hanya tanpa copy staging dan tanpa
// kunci per panggilan:
//
//   - Semua pemakaian slice pinjaman dibatasi pada satu panggilan Execute
//     kernel yang sinkron (Invocation bersifat borrowed; backend tidak
//     boleh menahannya). Pemilik storage wajib menjaga handle tetap hidup
//     selama Execute, persis seperti pada jalur ReaderAt.
//   - Bila storage tidak mendukung DirectAccess, span di luar kapasitas,
//     atau handle sudah dilepas, helper mengembalikan ok=false dan
//     pemanggil jatuh ke jalur ReadAt/WriteAt lama dengan semantik error
//     yang sama.
//   - Penulisan langsung ke output hanya dilakukan kernel setelah semua
//     pembacaan input selesai, atau pada jalur generik per-elemen yang
//     memang menyelang-seling baca/tulis seperti WriteAt hari ini. Jalur
//     elementwise contiguous yang menulis langsung ke storage output
//     wajib lolos penjaga aliasing sameStorage (output tidak boleh
//     berbagi storage dengan input mana pun), karena jalur terstage lama
//     menyalin seluruh input sebelum menulis output apa pun.

// directSpan mengembalikan sub-slice pinjaman sepanjang length byte pada
// Offset arg bila storage mendukung akses langsung dan span muat.
func directSpan(arg Argument, length int64) ([]byte, bool) {
	if arg.Storage == nil || length < 0 || arg.Offset < 0 {
		return nil, false
	}
	direct, ok := arg.Storage.(storage.DirectAccess)
	if !ok {
		return nil, false
	}
	data, ok := direct.DirectBytes()
	if !ok || arg.Offset > int64(len(data)) || length > int64(len(data))-arg.Offset {
		return nil, false
	}
	return data[arg.Offset : arg.Offset+length], true
}

// directAt mengembalikan sub-slice pinjaman selebar width pada offset byte
// absolut bila storage mendukung akses langsung dan span muat. Dipakai
// jalur generik per-elemen; offset sudah divalidasi overflow oleh
// byteOffset pemanggil.
func directAt(arg Argument, offset int64, width int) ([]byte, bool) {
	if arg.Storage == nil || offset < 0 || width < 0 {
		return nil, false
	}
	direct, ok := arg.Storage.(storage.DirectAccess)
	if !ok {
		return nil, false
	}
	data, ok := direct.DirectBytes()
	if !ok || offset > int64(len(data)) || int64(width) > int64(len(data))-offset {
		return nil, false
	}
	return data[offset : offset+int64(width)], true
}

// sameStorage melaporkan apakah dua handle menunjuk storage yang sama.
// Impl kedua wajib comparable (kontrak DirectAccess); bila perbandingan
// panik karena tipe tak comparable, fungsi mengasumsikan alias (konservatif:
// pemanggil jatuh ke jalur salin yang aman).
func sameStorage(a, b storage.Storage) (same bool) {
	if a == nil || b == nil {
		return false
	}
	defer func() {
		if recover() != nil {
			same = true
		}
	}()
	return a == b
}

// aliasesAnyInput melaporkan apakah storage output berbagi handle dengan
// storage input mana pun pada invocation yang sama.
func aliasesAnyInput(out Argument, call Invocation) bool {
	for _, in := range call.Inputs {
		if sameStorage(out.Storage, in.Storage) {
			return true
		}
	}
	return false
}

// spansOverlap melaporkan apakah dua slice byte berbagi memori yang sama
// (rentang alamat beririsan). Ini penjaga otoritatif untuk penulisan
// langsung ke storage output: dua handle retain-saudara atas alokasi yang
// sama (mis. view tensor) memiliki pointer handle berbeda tetapi span
// yang tumpang tindih — identitas handle saja tidak cukup.
func spansOverlap(a, b []byte) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	pa := reflect.ValueOf(a).Pointer()
	pb := reflect.ValueOf(b).Pointer()
	return pa < pb+uintptr(len(b)) && pb < pa+uintptr(len(a))
}

// borrowedSpanOverlaps melaporkan apakah span pinjaman arg (bila storage
// mendukung akses langsung) tumpang tindih dengan span target.
func borrowedSpanOverlaps(arg Argument, length int64, target []byte) bool {
	span, ok := directSpan(arg, length)
	if !ok {
		return false
	}
	return spansOverlap(span, target)
}

// storagesOverlap melaporkan apakah dua storage berbagi alokasi yang sama:
// handle identik, atau — untuk storage DirectAccess — byte backing yang
// tumpang tindih (handle retain-saudara/view atas alokasi yang sama).
// Storage heap/pool/arena/budget (budget mendelegasikan ke dasarnya)
// mengimplementasikan DirectAccess. Storage tanpa DirectAccess yang
// bukan handle identik (file/mmap/lazy) dianggap disjoint (jalur
// baca/tulis biasa mereka tidak dapat diverifikasi lebih jauh).
func storagesOverlap(a, b storage.Storage) bool {
	if sameStorage(a, b) {
		return true
	}
	da, okA := a.(storage.DirectAccess)
	db, okB := b.(storage.DirectAccess)
	if !okA || !okB {
		return false
	}
	ba, ok1 := da.DirectBytes()
	bb, ok2 := db.DirectBytes()
	if !ok1 || !ok2 {
		return false
	}
	return spansOverlap(ba, bb)
}

// hostLittleEndianCached adalah nilai hostLittleEndian() yang dihitung
// sekali saat inisialisasi paket; urutan byte host tidak berubah selama
// proses berjalan. Memanggil hostLittleEndian() pada setiap view akan
// menambah overhead tetap yang terukur pada op kecil (T44.2).
var hostLittleEndianCached = hostLittleEndian()

// float32DirectView mengembalikan view []float32 pinjaman atas byte storage
// arg bila storage mendukung DirectAccess, span sejajar 4 byte, dan host
// little-endian. View hanya boleh dipakai selama satu panggilan Execute
// sinkron yang meminjamnya (kontrak pinjaman yang sama dengan directSpan):
// tidak boleh disimpan melebihi panggilan itu, dan view atas input tidak
// boleh ditulis oleh kernel. Bila satu syarat pun tidak terpenuhi, ok=false
// dan pemanggil wajib jatuh ke jalur decode lama yang selalu benar.
func float32DirectView(arg Argument, count int64) ([]float32, bool) {
	if count < 0 || count > int64(^uint(0)>>1)/4 {
		return nil, false
	}
	span, ok := directSpan(arg, count*4)
	if !ok {
		return nil, false
	}
	if count == 0 {
		return []float32{}, true
	}
	if !hostLittleEndianCached || uintptr(unsafe.Pointer(&span[0]))%4 != 0 {
		return nil, false
	}
	if int64(len(span))/4 != count {
		return nil, false
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&span[0])), int(count)), true
}

// float64DirectView adalah pasangan float64 dari float32DirectView dengan
// syarat kesejajaran 8 byte.
func float64DirectView(arg Argument, count int64) ([]float64, bool) {
	if count < 0 || count > int64(^uint(0)>>1)/8 {
		return nil, false
	}
	span, ok := directSpan(arg, count*8)
	if !ok {
		return nil, false
	}
	if count == 0 {
		return []float64{}, true
	}
	if !hostLittleEndianCached || uintptr(unsafe.Pointer(&span[0]))%8 != 0 {
		return nil, false
	}
	if int64(len(span))/8 != count {
		return nil, false
	}
	return unsafe.Slice((*float64)(unsafe.Pointer(&span[0])), int(count)), true
}

// copyFloat32Direct menyalin values ke storage arg melalui view bertipe
// bila tersedia. Pemanggil wajib sudah selesai membaca semua input
// pinjaman sebelum memanggil helper ini (semantik yang sama dengan
// writeSIMDBytes/writeStageFloats: hasil lengkap sudah berada di buffer
// hasil sebelum penulisan ke storage output dimulai).
func copyFloat32Direct(arg Argument, values []float32) bool {
	view, ok := float32DirectView(arg, int64(len(values)))
	if !ok {
		return false
	}
	copy(view, values)
	return true
}

// copyFloat64Direct adalah pasangan float64 dari copyFloat32Direct.
func copyFloat64Direct(arg Argument, values []float64) bool {
	view, ok := float64DirectView(arg, int64(len(values)))
	if !ok {
		return false
	}
	copy(view, values)
	return true
}

// outputAliasesAnyInput melaporkan apakah storage output tumpang tindih
// dengan storage input mana pun. Dipakai penjaga in-place pada jalur
// kernel yang membaca/menulis menyelang: tanpa penjaga ini, penulisan
// awal menimpa input yang belum dibaca (hasil salah senyap, plus race
// antar worker paralel). Jalur yang menstage seluruh input sebelum
// menulis (elementwise contiguous, softmax, reduce-axes, matmul/conv
// terstage) tidak memerlukan penjaga ini.
func outputAliasesAnyInput(out Argument, inputs []Argument) bool {
	for _, in := range inputs {
		if storagesOverlap(out.Storage, in.Storage) {
			return true
		}
	}
	return false
}
