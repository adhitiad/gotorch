package fleet

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
)

// AuthenticateWorker memverifikasi secret worker yang disajikan dan
// mengembalikan binding fleet-nya. Syarat berlapis, semuanya wajib:
//
//   - provider menerima secret sebagai credential aktif (bukan
//     kedaluwarsa, bukan dicabut, bukan secret lama hasil rotasi);
//   - credential.ID memiliki record enrollment aktif pada layanan ini
//     (credential valid dari provider tetapi tidak pernah enrolled di
//     fleet ini ditolak);
//   - metadata credential cocok dengan record: kind service, WorkerID
//     sama dengan instance, tenant sama, dan action fleet:report
//     masih ada.
//
// Record yang kedaluwarsa menurut jam layanan ditolak walau jam
// provider sedikit berbeda. Kegagalan autentikasi provider dikembalikan
// apa adanya (rantai errs.ErrUnauthenticated dan sentinel credential
// TASK_22 utuh); kegagalan binding fleet membungkus
// ErrEnrollmentDenied.
func (s *EnrollmentService) AuthenticateWorker(ctx context.Context, presentedSecret string) (WorkerBinding, error) {
	if err := checkContext(ctx); err != nil {
		return WorkerBinding{}, err
	}
	auth, err := s.credentials.Authenticate(ctx, presentedSecret)
	if err != nil {
		return WorkerBinding{}, err
	}
	if auth.ViaPreviousSecret {
		return WorkerBinding{}, fmt.Errorf("%w: %w: rotated-out worker secret is not accepted", ErrEnrollmentDenied, errs.ErrUnauthenticated)
	}
	if err := auth.Validate(); err != nil {
		return WorkerBinding{}, fmt.Errorf("%w: %w", ErrEnrollmentDenied, err)
	}
	now := s.now()
	s.mu.RLock()
	defer s.mu.RUnlock()
	key, enrolled := s.byCredential[auth.Credential.ID]
	if !enrolled {
		return WorkerBinding{}, fmt.Errorf("%w: %w: credential is not enrolled in this fleet", ErrEnrollmentDenied, errs.ErrUnauthenticated)
	}
	record, ok := s.byInstance[key]
	if !ok {
		return WorkerBinding{}, fmt.Errorf("%w: %w: credential is not enrolled in this fleet", ErrEnrollmentDenied, errs.ErrUnauthenticated)
	}
	if record.Revoked {
		return WorkerBinding{}, fmt.Errorf("%w: instance %q enrollment was revoked", ErrEnrollmentRevoked, record.InstanceID)
	}
	if !record.ExpiresAt.IsZero() && !now.Before(record.ExpiresAt) {
		return WorkerBinding{}, fmt.Errorf("%w: %w: worker credential expired", credential.ErrCredentialExpired, ErrEnrollmentDenied)
	}
	cred := auth.Credential
	if cred.Kind != credential.KindService || cred.WorkerID != record.InstanceID ||
		cred.TenantID != record.TenantID || !cred.AllowsAction(ActionFleetReport) {
		return WorkerBinding{}, fmt.Errorf("%w: %w: worker credential does not match enrollment record", ErrEnrollmentDenied, errs.ErrUnauthorized)
	}
	return WorkerBinding{
		ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
		TrustDomain: record.TrustDomain, TenantID: record.TenantID, CredentialID: record.CredentialID,
		Generation: record.Generation, ExpiresAt: record.ExpiresAt,
	}, nil
}

// RotateWorkerCredential menerbitkan secret worker baru untuk worker
// yang mengautentikasi dirinya dengan secret aktif saat ini. Secret
// lama hasil rotasi kemudian ditolak oleh AuthenticateWorker
// (ViaPreviousSecret ditolak), sehingga rotasi adalah peralihan bersih
// yang dimediasi layanan, bukan jendela overlap senyap.
//
// Rotasi pada credential kedaluwarsa ditolak provider; jalan
// pemulihan untuk credential kedaluwarsa adalah enrollment baru lewat
// secret bootstrap segar (record kedaluwarsa tidak memblokir
// enrollment ulang).
func (s *EnrollmentService) RotateWorkerCredential(ctx context.Context, presentedSecret string) (credential.IssuedCredential, error) {
	if err := checkContext(ctx); err != nil {
		return credential.IssuedCredential{}, err
	}
	binding, err := s.AuthenticateWorker(ctx, presentedSecret)
	if err != nil {
		return credential.IssuedCredential{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// Verifikasi ulang di bawah lock tulis: autentikasi di luar lock bisa
	// basi oleh rotasi/revokasi konkuren. Secret yang disajikan harus
	// masih menjadi secret aktif dari credential yang sama dan record
	// enrollment-nya masih berlaku; bila tidak, tidak ada rotasi yang
	// dilakukan (menghindari respons sukses berisi secret yang sudah mati).
	recheckKey := enrollmentKey(binding.ClusterID, binding.GroupID, binding.InstanceID)
	recheckRecord, enrolledOK := s.byInstance[recheckKey]
	recheckAuth, recheckErr := s.credentials.Authenticate(ctx, presentedSecret)
	switch {
	case !enrolledOK || recheckRecord.Revoked || recheckRecord.CredentialID != binding.CredentialID:
		s.emit(EnrollmentAuditEvent{
			Time: s.now(), Action: "fleet.rotate",
			ClusterID: binding.ClusterID, GroupID: binding.GroupID, InstanceID: binding.InstanceID,
			TrustDomain: binding.TrustDomain, TenantID: string(binding.TenantID), CredentialID: binding.CredentialID,
			Outcome: "error", Reason: "rotate-stale-binding",
		})
		return credential.IssuedCredential{}, fmt.Errorf("%w: %w: worker enrollment changed during rotation", ErrEnrollmentDenied, errs.ErrUnauthorized)
	case recheckErr != nil:
		return credential.IssuedCredential{}, recheckErr
	case recheckAuth.ViaPreviousSecret || recheckAuth.Credential.ID != binding.CredentialID:
		s.emit(EnrollmentAuditEvent{
			Time: s.now(), Action: "fleet.rotate",
			ClusterID: binding.ClusterID, GroupID: binding.GroupID, InstanceID: binding.InstanceID,
			TrustDomain: binding.TrustDomain, TenantID: string(binding.TenantID), CredentialID: binding.CredentialID,
			Outcome: "error", Reason: "rotate-stale-secret",
		})
		return credential.IssuedCredential{}, fmt.Errorf("%w: %w: worker secret changed during rotation", ErrEnrollmentDenied, errs.ErrUnauthorized)
	case !recheckRecord.ExpiresAt.IsZero() && !s.now().Before(recheckRecord.ExpiresAt):
		s.emit(EnrollmentAuditEvent{
			Time: s.now(), Action: "fleet.rotate",
			ClusterID: binding.ClusterID, GroupID: binding.GroupID, InstanceID: binding.InstanceID,
			TrustDomain: binding.TrustDomain, TenantID: string(binding.TenantID), CredentialID: binding.CredentialID,
			Outcome: "error", Reason: "rotate-expired",
		})
		return credential.IssuedCredential{}, fmt.Errorf("%w: %w: worker credential expired", credential.ErrCredentialExpired, ErrEnrollmentDenied)
	}
	issued, err := s.credentials.Rotate(ctx, binding.CredentialID)
	if err != nil {
		s.emit(EnrollmentAuditEvent{
			Time: s.now(), Action: "fleet.rotate",
			ClusterID: binding.ClusterID, GroupID: binding.GroupID, InstanceID: binding.InstanceID,
			TrustDomain: binding.TrustDomain, TenantID: string(binding.TenantID), CredentialID: binding.CredentialID,
			Outcome: "error", Reason: "rotate-failed",
		})
		return credential.IssuedCredential{}, err
	}
	key := enrollmentKey(binding.ClusterID, binding.GroupID, binding.InstanceID)
	if record, ok := s.byInstance[key]; ok {
		record.ExpiresAt = issued.Credential.ExpiresAt
	}
	s.emit(EnrollmentAuditEvent{
		Time: s.now(), Action: "fleet.rotate",
		ClusterID: binding.ClusterID, GroupID: binding.GroupID, InstanceID: binding.InstanceID,
		TrustDomain: binding.TrustDomain, TenantID: string(binding.TenantID), CredentialID: binding.CredentialID,
		Outcome: "ok",
	})
	return issued, nil
}

// RevokeEnrollment mencabut enrollment satu instance. Pemanggil wajib
// menyajikan secret operator aktif dengan action fleet:revoke; secret
// worker sendiri tidak cukup. Pencabutan memanggil
// credential.Manager.Revoke sehingga secret worker langsung tidak
// dapat diautentikasi lagi oleh provider mana pun yang membaca record
// yang sama, dan record lokal ditandai revoked agar AuthenticateWorker
// juga menolaknya.
//
// Revoke bersifat idempoten: mencabut instance yang sudah dicabut
// mengembalikan record yang sama tanpa error.
func (s *EnrollmentService) RevokeEnrollment(ctx context.Context, clusterID, groupID, instanceID, operatorSecret string) (EnrollmentRecord, error) {
	if err := checkContext(ctx); err != nil {
		return EnrollmentRecord{}, err
	}
	now := s.now()
	deny := func(reason string, err error) (EnrollmentRecord, error) {
		s.emit(EnrollmentAuditEvent{
			Time: now, Action: "fleet.revoke",
			ClusterID: clusterID, GroupID: groupID, InstanceID: instanceID,
			Outcome: "denied", Reason: reason,
		})
		return EnrollmentRecord{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	auth, err := s.credentials.Authenticate(ctx, operatorSecret)
	if err != nil {
		return deny("unauthenticated", fmt.Errorf("%w: %w", ErrEnrollmentDenied, err))
	}
	if auth.ViaPreviousSecret {
		return deny("stale-secret", fmt.Errorf("%w: %w: rotated-out operator secret is not accepted", ErrEnrollmentDenied, errs.ErrUnauthenticated))
	}
	if err := auth.Validate(); err != nil {
		return deny("binding", fmt.Errorf("%w: %w", ErrEnrollmentDenied, err))
	}
	if !auth.Credential.AllowsAction(ActionFleetRevoke) {
		return deny("unauthorized", fmt.Errorf("%w: %w: operator credential lacks fleet revoke action", ErrEnrollmentDenied, errs.ErrUnauthorized))
	}
	key := enrollmentKey(clusterID, groupID, instanceID)
	record, ok := s.byInstance[key]
	if !ok {
		return deny("not-found", fmt.Errorf("%w: instance %q in group %q cluster %q", ErrEnrollmentNotFound, instanceID, groupID, clusterID))
	}
	if record.Revoked {
		s.emit(EnrollmentAuditEvent{
			Time: now, Action: "fleet.revoke",
			ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
			TrustDomain: record.TrustDomain, TenantID: string(record.TenantID), CredentialID: record.CredentialID,
			Outcome: "ok", Reason: "already-revoked",
		})
		return *record, nil
	}
	if err := s.credentials.Revoke(ctx, record.CredentialID); err != nil {
		s.emit(EnrollmentAuditEvent{
			Time: now, Action: "fleet.revoke",
			ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
			TrustDomain: record.TrustDomain, TenantID: string(record.TenantID), CredentialID: record.CredentialID,
			Outcome: "error", Reason: "revoke-failed",
		})
		return EnrollmentRecord{}, err
	}
	record.Revoked = true
	// Jejak idempotency episode ini dibersihkan: replay request lama
	// sesudah re-enroll tidak boleh mengembalikan record baru.
	s.deleteRequestsForInstanceLocked(key)
	s.emit(EnrollmentAuditEvent{
		Time: now, Action: "fleet.revoke",
		ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
		TrustDomain: record.TrustDomain, TenantID: string(record.TenantID), CredentialID: record.CredentialID,
		Outcome: "ok",
	})
	return *record, nil
}
