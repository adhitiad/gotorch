package nncompile

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// decoderStepGraph adalah satu spesialisasi graph langkah decode/
// prefill yang sudah terkompilasi beserta identitas input/outputnya.
type decoderStepGraph struct {
	compiled    *compiler.CompiledGraph
	inputs      *DecoderGraphInputs
	paramsByID  map[compiler.ValueID]*nn.Parameter
	logitsOut   compiler.ValueID
	kvKeyOuts   []compiler.ValueID
	kvValueOuts []compiler.ValueID
}

// CompiledDecoderSession adalah runtime sesi inkremental untuk satu
// DecoderOnlyModel terpilih (TASK_33 T33.3). Ia memakai ulang
// lifecycle cache TASK_30: state KV disimpan dalam
// transformer.KVState yang transaksional — state hanya berubah bila
// satu langkah graph berhasil penuh, dan tensor cache lama hanya
// dilepas setelah state baru terbentuk. Operasi cache yang berada di
// dalam graph adalah penggabungan kontigu key/value baru di belakang
// cache (op concat) dan proyeksi/output KV per layer; kepemilikan,
// validasi bentuk/dtype, perpindahan state, isolasi antar stream,
// dan penutupan tetap dikelola runtime sesi di luar graph.
// Materialisasi kontigu ini bukan kernel paged-attention.
//
// Setiap langkah adalah spesialisasi bentuk statis tersendiri
// (batch, token baru, panjang KV total) sesuai DecoderLoweringContract;
// graph terkompilasi di-cache per spesialisasi dalam sesi. Langkah
// decode memakai bentuk statis terbucket secara default (ADR-0022):
// kapasitas KV adalah pow2 terkecil yang memuat panjang baru, masker
// atensi lengkap disediakan per langkah sebagai input, dan state
// kanonis tetap exact-length — sehingga kompilasi graph hanya terjadi
// sekali per bucket, bukan per token. DecoderSessionOptions.ExactShapes
// mengembalikan perilaku exact lama (kompilasi per panjang). Semua
// parameter model masuk sebagai input seeded per eksekusi — graph
// yang ter-cache tidak pernah membekukan nilai parameter sebagai
// konstanta waktu kompilasi, sehingga mutasi parameter antar langkah
// teramati oleh langkah berikutnya. Step diserialisasi oleh mutex
// sesi (satu stream), sama seperti KVState eager; sesi-sesi berbeda
// boleh berjalan konkuren.
//
// Optimasi pipeline default compiler bersifat opt-in lewat
// DecoderSessionOptions.Optimize (T33.4): terukur ~1,5 detik per
// kompilasi graph pada model uji dua layer, sementara setiap langkah
// decode adalah spesialisasi baru — mengaktifkan pipeline secara
// default akan mendominasi latensi decode per token. Aktifkan hanya
// bila bentuk langkah yang sama dipakai ulang berkali-kali (mis.
// batch statis tetap); paritasnya terhadap graph referensi dan eager
// dipin oleh TestDecoderStepGraphPipelineDifferential dan
// TestCompiledDecoderSessionOptimizedParity.
type CompiledDecoderSession struct {
	mu          sync.Mutex
	model       *transformer.DecoderOnlyModel
	params      map[string]*nn.Parameter
	arch        DecoderArchitectureSpec
	dtype       dtype.DType
	key         generation.PrefixCacheKey
	compilerS   *compiler.Session
	graphs      map[string]*decoderStepGraph
	state       *transformer.KVState
	batch       int64
	rotary      *transformer.RotaryEmbedding
	optimize    bool
	exactShapes bool
	closed      bool
}

// DecoderSessionOptions mengonfigurasi CompiledDecoderSession.
// Nilai nol adalah perilaku default: tanpa pipeline optimasi.
type DecoderSessionOptions struct {
	// Optimize menjalankan pipeline optimasi default compiler
	// (shape propagation, constant fold, CSE, DCE, layout, fusion)
	// pada setiap graph langkah baru sebelum kompilasi. Pipeline
	// transaksional dan paritasnya terdiferensial-teruji, tetapi
	// biayanya per spesialisasi baru terukur besar relatif terhadap
	// kompilasi tanpa optimasi; aktifkan hanya bila spesialisasi
	// yang sama dipakai ulang cukup sering untuk mengimbanginya.
	Optimize bool
	// ExactShapes menonaktifkan bucketing kapasitas KV (ADR-0022) pada
	// langkah decode: setiap panjang KV menjadi spesialisasi exact
	// tersendiri dengan masker kausal bake-in, persis perilaku sebelum
	// bucketing. Default (false) memakai bucket pow2 per kapasitas
	// sehingga kompilasi diamortisasi antar token.
	ExactShapes bool
}

// NewCompiledDecoderSession membuat sesi dengan opsi default
// (tanpa pipeline optimasi); lihat NewCompiledDecoderSessionWithOptions.
func NewCompiledDecoderSession(model *transformer.DecoderOnlyModel, params map[string]*nn.Parameter, key generation.PrefixCacheKey) (*CompiledDecoderSession, error) {
	return NewCompiledDecoderSessionWithOptions(model, params, key, DecoderSessionOptions{})
}

// NewCompiledDecoderSessionWithOptions membuat sesi untuk model dengan parameter
// logis (nama sesuai DecoderLoweringContract.ExpectedParameterShapes).
// Kunci prefix: kunci nol berarti mode lokal legacy tanpa identitas
// semantik; kunci non-nol wajib terbukti (Proven) dalam pengertian
// TASK_30 — model revision, tokenizer, position, attention, dan
// tenant wajib terisi — karena kunci yang tidak terbukti tidak boleh
// dipakai untuk isolasi cache. Konstruksi memvalidasi arsitektur
// turunan model, himpunan parameter lengkap, dan keberadaan RoPE
// sebelum sesi siap dipakai. Parameter dan model tetap dimiliki
// pemanggil; sesi tidak menutupnya.
func NewCompiledDecoderSessionWithOptions(model *transformer.DecoderOnlyModel, params map[string]*nn.Parameter, key generation.PrefixCacheKey, opts DecoderSessionOptions) (*CompiledDecoderSession, error) {
	if model == nil || model.ModuleBase == nil {
		return nil, fmt.Errorf("%w: nil transformer DecoderOnlyModel", errs.ErrInvalidArgument)
	}
	if !key.IsZero() && !key.Proven() {
		return nil, fmt.Errorf("%w: decoder session prefix key is not proven (model revision, tokenizer, position, attention, tenant required)", errs.ErrInvalidArgument)
	}
	if len(model.Blocks) == 0 || model.Blocks[0] == nil || model.Blocks[0].Attention == nil || model.Blocks[0].Attention.Rotary == nil {
		return nil, fmt.Errorf("%w: compiled decoder session requires RoPE-positioned decoder blocks", errs.ErrUnsupportedOperation)
	}
	embedding, ok := params["embedding.weight"]
	if !ok || embedding == nil || embedding.Value() == nil {
		return nil, fmt.Errorf("%w: decoder session requires the embedding.weight parameter", errs.ErrInvalidArgument)
	}
	embeddingMeta, err := embedding.Value().Metadata()
	if err != nil {
		return nil, fmt.Errorf("%w: embedding.weight metadata: %v", errs.ErrInvalidState, err)
	}
	sessionDType := embeddingMeta.DType()
	if sessionDType != dtype.Float32 && sessionDType != dtype.Float64 {
		return nil, fmt.Errorf("%w: decoder session parameter dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, sessionDType)
	}
	arch, err := decoderArchSpecFromModel(model)
	if err != nil {
		return nil, err
	}
	probe := DecoderLoweringContract{
		Architecture:   arch,
		Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: 1, DType: sessionDType},
	}
	probeBuilder := NewBuilder("decoder-session-probe")
	if _, err := probe.LowerInputs(probeBuilder, params); err != nil {
		return nil, fmt.Errorf("%w: decoder session parameters do not match model architecture: %v", errs.ErrInvalidArgument, err)
	}
	state, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		return nil, err
	}
	compilerSession := compiler.NewSession(compiler.DefaultSessionConfig())
	if err := compilerSession.Start(context.Background()); err != nil {
		_ = state.Close()
		return nil, fmt.Errorf("start decoder compiler session: %w", err)
	}
	return &CompiledDecoderSession{
		model:       model,
		params:      params,
		arch:        arch,
		dtype:       sessionDType,
		key:         key,
		compilerS:   compilerSession,
		graphs:      make(map[string]*decoderStepGraph),
		state:       state,
		rotary:      model.Blocks[0].Attention.Rotary,
		optimize:    opts.Optimize,
		exactShapes: opts.ExactShapes,
	}, nil
}

// Key mengembalikan identitas prefix sesi (provanance TASK_30).
func (s *CompiledDecoderSession) Key() generation.PrefixCacheKey {
	if s == nil {
		return generation.PrefixCacheKey{}
	}
	return s.key
}

// Len mengembalikan jumlah token yang sudah tercache dalam sesi.
func (s *CompiledDecoderSession) Len() int64 {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == nil {
		return 0
	}
	return s.state.Len()
}

// Reset membuang seluruh cache sesi dan mengembalikan sesi ke
// keadaan kosong (langkah berikutnya adalah prefill baru). Graph
// terkompilasi per spesialisasi dipertahankan.
func (s *CompiledDecoderSession) Reset() error {
	if s == nil {
		return fmt.Errorf("%w: nil compiled decoder session", errs.ErrInvalidArgument)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return fmt.Errorf("%w: compiled decoder session is closed", errs.ErrInvalidState)
	}
	next, err := transformer.NewKVState(len(s.model.Blocks))
	if err != nil {
		return err
	}
	old := s.state
	s.state = next
	s.batch = 0
	return old.Close()
}

// Close melepas cache sesi dan menghentikan sesi compiler internal.
// Close berulang aman; model dan parameter pemanggil tidak ditutup.
func (s *CompiledDecoderSession) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	state := s.state
	s.state = nil
	compilerSession := s.compilerS
	s.mu.Unlock()
	var firstErr error
	if state != nil {
		if err := state.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if compilerSession != nil {
		if err := compilerSession.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (s *CompiledDecoderSession) checkOpenLocked() error {
	if s.closed {
		return fmt.Errorf("%w: compiled decoder session is closed", errs.ErrInvalidState)
	}
	return nil
}
