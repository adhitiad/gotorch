package gateway

import (
	"bytes"
	"errors"
	"net/http"
	"strconv"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// limitedBufferWriter membatasi ukuran profil yang ditangkap endpoint.
type limitedBufferWriter struct {
	buf       *bytes.Buffer
	remaining int64
}

func (w *limitedBufferWriter) Write(p []byte) (int, error) {
	if int64(len(p)) > w.remaining {
		return 0, errors.New("profile exceeds size limit")
	}
	w.remaining -= int64(len(p))
	return w.buf.Write(p)
}

// Batas endpoint profil: mahal dan opt-in, jadi durasi dan ukuran hasil
// dibatasi lebih ketat daripada batas umum CaptureProfile.
const (
	maxGatewayProfileSeconds = 10
	maxGatewayProfileBytes   = 16 << 20
)

// gatewayFDCacheTTL membatasi frekuensi pemindaian /proc/self/fd oleh
// snapshot kesehatan: healthz publik tidak boleh memaksa pembacaan
// direktori OS pada setiap hit yang tidak terautentikasi.
const gatewayFDCacheTTL = 5 * time.Second

// cachedFileDescriptors mengembalikan hitungan FD proses yang disimpan
// singkat (maksimum gatewayFDCacheTTL), menghitung ulang sesudahnya.
func (s *Server) cachedFileDescriptors() observability.FDInfo {
	now := s.now()
	s.fdMu.Lock()
	defer s.fdMu.Unlock()
	if s.fdCacheSet && now.Sub(s.fdCachedAt) < gatewayFDCacheTTL {
		return s.fdCache
	}
	s.fdCache = observability.CollectFileDescriptors()
	s.fdCachedAt = now
	s.fdCacheSet = true
	return s.fdCache
}

// healthSnapshot membangun snapshot kesehatan server dari state router
// dan direktori saat ini. Liveness selalu alive selama handler ini
// berjalan; readiness mengikuti model terdaftar; draining mengikuti
// Shutdown server atau router yang stopped.
func (s *Server) healthSnapshot() observability.HealthSnapshot {
	fd := s.cachedFileDescriptors()
	inputs := observability.HealthInputs{
		Ready:           len(s.models) > 0,
		Draining:        s.draining.Load(),
		FileDescriptors: &fd,
		Queues: []observability.QueueSnapshot{{
			Name:     "gateway",
			Depth:    s.Stats().Active,
			Capacity: 0,
		}},
	}
	if router := s.router.Load(); router != nil {
		router.mu.Lock()
		stopped := router.stopped
		pending := len(router.pending)
		sessions := len(router.affinity)
		router.mu.Unlock()
		if stopped {
			inputs.Draining = true
		}
		inputs.Queues = []observability.QueueSnapshot{{
			Name:     "gateway",
			Depth:    int64(pending),
			Capacity: int64(router.cfg.MaxQueue),
		}}
		inputs.Sessions = int64(sessions)
		if dir := router.cfg.Directory; dir != nil {
			inputs.Workers = countWorkerViews(dir.List())
		}
	}
	snap, err := observability.CollectHealth(inputs)
	if err != nil {
		// Masukan dibangun internal dan tervalidasi; fallback minimal
		// tetap valid secara struktural bila terjadi kesalahan tak
		// terduga, alih-alih mengembalikan snapshot nol.
		return observability.HealthSnapshot{
			CollectedAt: s.now(),
			Liveness:    observability.LivenessAlive,
			Readiness:   observability.ReadinessNotReady,
			State:       observability.HealthStateNotReady,
			Reason:      observability.HealthReasonUnknown,
		}
	}
	return snap
}

func countWorkerViews(views []RegistrationView) observability.WorkerCounts {
	counts := observability.WorkerCounts{Total: len(views)}
	for _, view := range views {
		if view.Expired {
			counts.Expired++
			continue
		}
		switch view.State {
		case ModelReady:
			counts.Ready++
		case ModelLoading:
			counts.Loading++
		case ModelDraining:
			counts.Draining++
		case ModelUnloaded:
			counts.Unloaded++
		}
	}
	return counts
}

// handleProfile mengambil profil runtime mahal secara opt-in. Ia
// mewajibkan scope diagnostics:profile pada mode terautentikasi,
// membatasi durasi CPU dan ukuran hasil, serta menandai respons
// no-store. Mode lokal tanpa autentikasi tidak memiliki identitas
// untuk diperiksa (sama seperti endpoint diagnostik lain) dan tetap
// tunduk pada batas durasi/ukuran yang sama.
func (s *Server) handleProfile(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.requireScope(w, r, ScopeDiagnosticsProfile, "diagnostics.profile") {
		return
	}
	kind := observability.ProfileKind(r.URL.Query().Get("kind"))
	if kind == "" {
		kind = observability.ProfileKindCPU
	}
	seconds := 1
	if raw := r.URL.Query().Get("seconds"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 1 || parsed > maxGatewayProfileSeconds {
			writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_profile_seconds", "profile seconds out of range")
			return
		}
		seconds = parsed
	}
	if kind != observability.ProfileKindCPU && kind != observability.ProfileKindHeap {
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_profile_kind", "unsupported profile kind")
		return
	}
	var buf bytes.Buffer
	limited := &limitedBufferWriter{buf: &buf, remaining: maxGatewayProfileBytes}
	if err := observability.CaptureProfile(r.Context(), kind, seconds, limited); err != nil {
		writeError(w, r, http.StatusInternalServerError, "upstream_error", "profile_failed", "failed to capture profile")
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Length", strconv.Itoa(buf.Len()))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(buf.Bytes())
}
