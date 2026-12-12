package nn

import (
	"errors"
	"fmt"
	"reflect"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Module adalah simpul pohon model yang memiliki parameter, buffer, dan modul anak.
type Module interface {
	Name() string
	Parameters() []NamedParameter
	Buffers() []NamedBuffer
	Train(enabled bool)
	IsTraining() bool
	Close() error
}

// ModuleBase adalah implementasi Module yang bisa disisipkan ke layer buatan pengguna.
type ModuleBase struct {
	mu       sync.RWMutex
	name     string
	children []Module
	params   map[string]*Parameter
	buffers  map[string]*Buffer
	training bool
	closed   bool
}

// NewModule membuat ModuleBase dengan nama yang divalidasi.
func NewModule(name string) (*ModuleBase, error) {
	if err := validateName(name); err != nil {
		return nil, err
	}
	return &ModuleBase{
		name:     name,
		params:   make(map[string]*Parameter),
		buffers:  make(map[string]*Buffer),
		training: true,
	}, nil
}

// Name mengembalikan nama modul.
func (m *ModuleBase) Name() string {
	if m == nil {
		return ""
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.name
}

// RegisterModule menambahkan modul anak dengan nama unik.
//
// Nama anak dibaca sebelum lock diambil dan Train diteruskan
// setelah lock dilepas (bug-hunt B3): memanggil Name()/Train()
// pada modul yang sama dengan penerima saat lock ditahan
// deadlock RWMutex yang tidak reentrant. Registrasi diri dan
// siklus antar-modul ditolak eksplisit agar Parameters/Train/Close
// tidak pernah rekursi tak berhingga.
func (m *ModuleBase) RegisterModule(child Module) error {
	if m == nil || child == nil {
		return errs.ErrInvalidArgument
	}
	name := child.Name()
	if name == "" {
		return errs.ErrInvalidArgument
	}
	if err := validateName(name); err != nil {
		return err
	}
	if base := moduleBaseOf(child); base != nil && base.subtreeContains(m) {
		return fmt.Errorf("%w: module %q membentuk siklus dengan %q", errs.ErrInvalidArgument, name, m.name)
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return errs.ErrInvalidState
	}
	if _, exists := m.params[name]; exists {
		m.mu.Unlock()
		return fmt.Errorf("%w: duplicate module name %q", errs.ErrInvalidArgument, name)
	}
	if _, exists := m.buffers[name]; exists {
		m.mu.Unlock()
		return fmt.Errorf("%w: duplicate module name %q", errs.ErrInvalidArgument, name)
	}
	for _, existing := range m.children {
		if existing.Name() == name {
			m.mu.Unlock()
			return fmt.Errorf("%w: duplicate module name %q", errs.ErrInvalidArgument, name)
		}
	}
	m.children = append(m.children, child)
	training := m.training
	m.mu.Unlock()
	child.Train(training)
	return nil
}

// moduleBaseOf mengekstrak *ModuleBase dari modul yang merupakan
// *ModuleBase itu sendiri atau struct yang meng-embed *ModuleBase
// (pola seluruh modul nn/transformer/peft). Nilai nil untuk modul
// kustom tanpa embed tersebut.
func moduleBaseOf(mod Module) *ModuleBase {
	if base, ok := mod.(*ModuleBase); ok {
		return base
	}
	value := reflect.ValueOf(mod)
	if value.Kind() != reflect.Pointer || value.IsNil() {
		return nil
	}
	elem := value.Elem()
	if elem.Kind() != reflect.Struct {
		return nil
	}
	baseType := reflect.TypeOf((*ModuleBase)(nil))
	elemType := elem.Type()
	for i := 0; i < elemType.NumField(); i++ {
		structField := elemType.Field(i)
		if !structField.Anonymous || structField.Type != baseType {
			continue
		}
		field := elem.Field(i)
		if field.IsNil() {
			return nil
		}
		base, _ := field.Interface().(*ModuleBase)
		return base
	}
	return nil
}

// subtreeContains melaporkan apakah target ada di dalam subtree
// yang berakar di m (termasuk m sendiri). Kunjungan dibatasi
// visited-set agar aman terhadap siklus yang terlanjur ada.
func (m *ModuleBase) subtreeContains(target *ModuleBase) bool {
	if m == nil || target == nil {
		return false
	}
	visited := make(map[*ModuleBase]bool)
	stack := []*ModuleBase{m}
	for len(stack) > 0 {
		current := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if current == target {
			return true
		}
		if visited[current] {
			continue
		}
		visited[current] = true
		current.mu.RLock()
		children := append([]Module(nil), current.children...)
		current.mu.RUnlock()
		for _, child := range children {
			if childBase := moduleBaseOf(child); childBase != nil {
				stack = append(stack, childBase)
			}
		}
	}
	return false
}

// ReplaceModule menggantikan satu modul anak yang sudah terdaftar dengan
// modul pengganti lain. Pengganti wajib mempertahankan nama modul lama
// agar nama parameter terkuantifikasi penuh (StateDict) tetap stabil;
// mode latih induk diteruskan ke pengganti. Penggantian dipakai misalnya
// untuk menukar Linear menjadi representasi terkuantisasi tanpa mengubah
// pohon modul di sekitarnya.
func (m *ModuleBase) ReplaceModule(old, replacement Module) error {
	if m == nil || old == nil || replacement == nil {
		return errs.ErrInvalidArgument
	}
	// Nama dibaca sebelum lock dan Train diteruskan sesudah unlock,
	// dengan alasan yang sama seperti RegisterModule (bug-hunt B3).
	oldName := old.Name()
	replacementName := replacement.Name()
	if replacementName != oldName {
		return fmt.Errorf("%w: replacement module %q must keep name %q", errs.ErrInvalidArgument, replacementName, oldName)
	}
	if base := moduleBaseOf(replacement); base != nil && replacement != old && base.subtreeContains(m) {
		return fmt.Errorf("%w: replacement module %q membentuk siklus dengan %q", errs.ErrInvalidArgument, replacementName, m.name)
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return errs.ErrInvalidState
	}
	for index, child := range m.children {
		if child == old {
			m.children[index] = replacement
			training := m.training
			m.mu.Unlock()
			replacement.Train(training)
			return nil
		}
	}
	m.mu.Unlock()
	return fmt.Errorf("%w: module %q is not a child of %q", errs.ErrInvalidArgument, oldName, m.name)
}

// RegisterParameter menambahkan parameter dengan nama lokal yang unik.
func (m *ModuleBase) RegisterParameter(name string, parameter *Parameter) error {
	if m == nil || parameter == nil {
		return errs.ErrInvalidArgument
	}
	if err := validateName(name); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return errs.ErrInvalidState
	}
	if _, exists := m.params[name]; exists {
		return fmt.Errorf("%w: duplicate parameter %q", errs.ErrInvalidArgument, name)
	}
	if _, exists := m.buffers[name]; exists {
		return fmt.Errorf("%w: duplicate parameter %q", errs.ErrInvalidArgument, name)
	}
	m.params[name] = parameter
	return nil
}

// RegisterBuffer menambahkan buffer dengan nama lokal yang unik.
func (m *ModuleBase) RegisterBuffer(name string, buffer *Buffer) error {
	if m == nil || buffer == nil {
		return errs.ErrInvalidArgument
	}
	if err := validateName(name); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return errs.ErrInvalidState
	}
	if _, exists := m.buffers[name]; exists {
		return fmt.Errorf("%w: duplicate buffer %q", errs.ErrInvalidArgument, name)
	}
	if _, exists := m.params[name]; exists {
		return fmt.Errorf("%w: duplicate buffer %q", errs.ErrInvalidArgument, name)
	}
	m.buffers[name] = buffer
	return nil
}

// Parameters mengembalikan seluruh parameter pohon modul, diurutkan berdasarkan nama.
func (m *ModuleBase) Parameters() []NamedParameter {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	local := make([]NamedParameter, 0, len(m.params))
	for name, parameter := range m.params {
		local = append(local, NamedParameter{Name: joinName(m.name, name), Parameter: parameter})
	}
	children := append([]Module(nil), m.children...)
	m.mu.RUnlock()
	result := local
	for _, child := range children {
		for _, named := range child.Parameters() {
			result = append(result, NamedParameter{Name: joinName(m.name, named.Name), Parameter: named.Parameter})
		}
	}
	sort.Slice(result, func(i, j int) bool { return result[i].Name < result[j].Name })
	return result
}

// Buffers mengembalikan seluruh buffer persisten pohon modul, diurutkan berdasarkan nama.
func (m *ModuleBase) Buffers() []NamedBuffer {
	if m == nil {
		return nil
	}
	m.mu.RLock()
	local := make([]NamedBuffer, 0, len(m.buffers))
	for name, buffer := range m.buffers {
		if buffer.Persistent() {
			local = append(local, NamedBuffer{Name: joinName(m.name, name), Buffer: buffer})
		}
	}
	children := append([]Module(nil), m.children...)
	m.mu.RUnlock()
	result := local
	for _, child := range children {
		for _, named := range child.Buffers() {
			result = append(result, NamedBuffer{Name: joinName(m.name, named.Name), Buffer: named.Buffer})
		}
	}
	sort.Slice(result, func(i, j int) bool { return result[i].Name < result[j].Name })
	return result
}

// Train mengatur mode latih untuk modul dan seluruh anaknya.
func (m *ModuleBase) Train(enabled bool) {
	if m == nil {
		return
	}
	m.mu.Lock()
	m.training = enabled
	children := append([]Module(nil), m.children...)
	m.mu.Unlock()
	for _, child := range children {
		child.Train(enabled)
	}
}

// IsTraining melaporkan mode modul.
func (m *ModuleBase) IsTraining() bool {
	if m == nil {
		return false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.training
}

// IsClosed melaporkan apakah modul sudah ditutup. Akses terkurung lock
// yang sama dengan Close sehingga aman dibaca konkuren dengan Close.
func (m *ModuleBase) IsClosed() bool {
	if m == nil {
		return true
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.closed
}

// Close menutup anak, parameter, dan buffer dalam urutan terbalik.
func (m *ModuleBase) Close() error {
	if m == nil {
		return errs.ErrInvalidArgument
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	// Tandai tertutup SEBELUM mengosongkan koleksi: registrasi selama
	// jendela penutupan ditolak, sehingga tidak ada modul/parameter/
	// buffer yang terdaftar setelah drain luput dari Close. Error dari
	// anak tidak lagi mengembalikan modul ke keadaan terbuka dengan
	// koleksi yang sudah kosong.
	m.closed = true
	children := append([]Module(nil), m.children...)
	m.children = nil
	parameters := make([]*Parameter, 0, len(m.params))
	for _, parameter := range m.params {
		parameters = append(parameters, parameter)
	}
	m.params = make(map[string]*Parameter)
	buffers := make([]*Buffer, 0, len(m.buffers))
	for _, buffer := range m.buffers {
		buffers = append(buffers, buffer)
	}
	m.buffers = make(map[string]*Buffer)
	m.mu.Unlock()

	var closeErr error
	for index := len(children) - 1; index >= 0; index-- {
		closeErr = errors.Join(closeErr, children[index].Close())
	}
	for index := len(parameters) - 1; index >= 0; index-- {
		closeErr = errors.Join(closeErr, parameters[index].Close())
	}
	for index := len(buffers) - 1; index >= 0; index-- {
		closeErr = errors.Join(closeErr, buffers[index].Close())
	}
	if closeErr != nil {
		return closeErr
	}
	return nil
}

func joinName(prefix, name string) string {
	if prefix == "" {
		return name
	}
	return prefix + "." + name
}
