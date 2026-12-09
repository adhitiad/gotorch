# Signed Annotated Tags dan Verifikasi Signature — T25.4.3

> **Status:** Ditetapkan 9 Desember 2026 sebagai hasil T25.4.3, berdasarkan [Audit Histori Versi](VERSION_AUDIT.md) T25.4.0 dan [Kebijakan Versioning](VERSIONING.md) T25.4.1.
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.4.

Setiap Git tag yang digunakan untuk menerbitkan release GoTorch **wajib** berupa signed annotated tag: teranotasi, ditandatangani secara kriptografis oleh trusted signer repository, dan dapat diverifikasi secara independen oleh siapa pun tanpa akses khusus. Tag biasa (lightweight maupun annotated tanpa signature) tidak pernah cukup untuk menerbitkan rilis.

## 1. Metode signing: SSH (ed25519)

Metode yang ditetapkan adalah **SSH signing** dengan tipe kunci `ssh-ed25519`:

- Git mendukung format ini secara bawaan (`gpg.format = ssh`), dan GitHub menampilkan signature SSH yang terdaftar sebagai terverifikasi pada akun.
- Verifikasi hanya membutuhkan `ssh-keygen` (tersedia di runner GitHub dan di workstation pemilik), tanpa keyring GPG dan tanpa perangkat lunak tambahan.
- Public key berupa satu baris teks yang dapat disimpan di repository sebagai daftar kepercayaan; fingerprint dapat diturunkan darinya secara mekanis untuk setiap pemeriksaan.

Alternatif GPG ditolak untuk saat ini dengan alasan yang dinyatakan eksplisit: tidak ada toolchain GPG yang terpasang pada mesin pemilik ketika kebijakan ini ditetapkan, sehingga memandatkan GPG berarti menjadikan rilis pertama bergantung pada instalasi baru yang belum terbukti dapat ditandatangani dan diverifikasi di lingkungan ini. Bila organisasi signing berubah (misalnya signer kedua dengan kartu pintar), metode dapat ditambah sebagai signer kedua dalam daftar yang sama; mengubah metode adalah perubahan kebijakan yang dinyatakan eksplisit, bukan penggantian diam-diam.

Batasan yang dinyatakan sejak awal: signature yang valid membuktikan **keaslian tag** — bahwa pemegang private key yang cocok dengan public key di daftar tepercaya membuat tag itu pada objek yang ditunjuk. Signature **tidak** membuktikan keamanan atau kebenaran kode pada commit tersebut. Karena itu signature selalu dikombinasikan dengan pemeriksaan pipeline rilis yang sudah ada: verifikasi native tiga platform, validasi dokumentasi, konsistensi versi, checksums `SHA256SUMS`/`SOURCE_SHA256SUMS`, manifest artefak, dan build provenance (attestation) dari workflow rilis.

## 2. Trusted signers

Daftar resmi signer tepercaya adalah file [`.github/signing-keys/allowed_signers`](../../.github/signing-keys/allowed_signers) di repository. Format per baris: `principal keytype base64 comment`. Baris komentar diawali `#`. CI dan prosedur verifikasi lokal hanya menerima signer yang fingerprint-nya diturunkan dari file ini.

| Principal (email signer) | Pemilik | Tipe kunci | Fingerprint (SHA256) | Berlaku sejak | Status |
|---|---|---|---|---|---|
| `68454354+adhitiad@users.noreply.github.com` | adhitiad (repo owner) | `ssh-ed25519` | `SHA256:kN/lPfjnopM/A4/ZGB/OH286wdW6unrx2MiWMzowAuA` | 2026-12-09 | Aktif |

Aturan daftar ini:

- Public key boleh disimpan di repository; **private key tidak pernah** disimpan di repository, di CI, atau di artefak rilis mana pun.
- Baris hanya boleh ditambah/dihapus melalui commit yang dinyatakan sebagai perubahan kebijakan signing. Menghapus baris adalah pencabutan kepercayaan untuk verifikasi-tag-baru (§6); menambah baris adalah penambahan signer resmi.
- Principal pada baris harus sama dengan `user.email` yang dipakai git saat menandatangani (identitas committer), supaya sidik jari dan identitas manusia tetap dapat diaudit berdampingan.
- Registrasi public key yang sama pada akun GitHub pemilik (Settings → SSH and GPG keys → New SSH key, *Key type: Signing*) adalah langkah pelengkap oleh pemilik akun agar tampilan web GitHub menandai commit/tag sebagai Verified. Pendaftaran lewat API membutuhkan scope `admin:ssh_signing_key` yang tidak dimiliki token otomatis saat kebijakan ini dibuat, sehingga langkah web tersebut tetap menjadi tindakan pemilik; verifikasi CI tidak bergantung padanya karena daftar kepercayaan repo adalah otoritasnya.

### Perlindungan private key saat ini

Private key signer aktif berada di mesin pemilik pada `~/.ssh/gotorch_tag_signing_ed25519`, dibuat khusus untuk signing tag (bukan kunci autentikasi SSH generik), dengan komentar `gotorch-tag-signing`. Ia dibuat tanpa passphrase agar penandatanganan dapat berjalan di lingkungan tanpa agen interaktif; kompensasinya adalah perlindungan file oleh ACL profil pengguna Windows dan disiplin rotasi pada §6. Migrasi ke passphrase + `ssh-agent` (atau kunci perangkat keras) adalah peningkatan yang direkomendasikan dan dapat dilakukan melalui rotasi normal tanpa mengubah format verifikasi siapa pun.

## 3. Setup signing key (reproduksi dari nol)

```bash
# 1) Buat pasangan kunci khusus signing (jangan pakai ulang kunci login).
#    Di Windows PowerShell, argumen kosong untuk -N harus dimasukkan via cmd:
#    cmd /c "ssh-keygen -t ed25519 -f %USERPROFILE%\.ssh\gotorch_tag_signing_ed25519 -C \"<email> gotorch-tag-signing\" -N \"\""
ssh-keygen -t ed25519 -f ~/.ssh/gotorch_tag_signing_ed25519 -C "<email> gotorch-tag-signing"

# 2) Konfigurasi Git untuk memakai kunci tersebut bagi tag signing.
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/gotorch_tag_signing_ed25519.pub

# 3) Simpan public key sebagai baris trusted signer:
#    <user.email> ssh-ed25519 <base64> gotorch-tag-signing
#    ke .github/signing-keys/allowed_signers, lalu commit file itu.
#    Catat ssh-keygen -lf <file.pub> ke tabel trusted signers di dokumen ini.

# 4) (Pemilik akun) Daftarkan public key yang sama di GitHub sebagai Signing key.
```

## 4. Menandatangani tag rilis

Tag rilis dibuat hanya pada commit persiapan rilis yang gate-nya hijau (§11 VERSIONING.md), dan selalu dengan `-s`:

```bash
git tag -s -a vX.Y.Z -m "GoTorch vX.Y.Z"
git -c gpg.ssh.allowedSignersFile=.github/signing-keys/allowed_signers verify-tag vX.Y.Z
git push origin vX.Y.Z
```

Perintah verifikasi kedua harus berhasil sebelum push. Tag yang tidak ditandatangani, lightweight tag, atau tag yang ditandatangani kunci di luar daftar tepercaya akan ditolak CI workflow rilis dan workflow publish module (§5), sehingga rilis seharusnya tidak pernah dipublikasikan dari tag semacam itu.

## 5. Verifikasi signature

### Oleh CI (fail-closed)

Script [`.github/scripts/verify-tag-signature.ps1`](../../.github/scripts/verify-tag-signature.ps1) berjalan sebagai job `Tag signature` pada kedua workflow yang terpicu oleh push tag (`release.yml` — sebelum release-gate — dan `publish-go-module.yml` — sebelum permintaan ke Go proxy). Script memeriksa:

1. Daftar signer ada di `.github/signing-keys/allowed_signers` dan tidak kosong.
2. Fingerprint setiap signer diturunkan dari file itu dengan `ssh-keygen -lf`; baris yang tidak dapat diparse adalah kegagalan.
3. Tag adalah annotated tag (`git cat-file -t` mengembalikan `tag`); lightweight tag ditolak.
4. Objek tag memuat blok `BEGIN SSH SIGNATURE`.
5. `git verify-tag` dengan `gpg.ssh.allowedSignersFile` yang menunjuk file repo berhasil dan melaporkan `Good "git" signature`.
6. Fingerprint pada output verifikasi terdaftar persis dalam himpunan fingerprint langkah 2. Signer di luar daftar — termasuk signature valid secara kriptografis oleh kunci lain — ditolak sebagai tidak dipercaya.

Sebarang kegagalan membuat job gagal dan rilis tidak dipublikasikan. Perilaku ini terverifikasi dengan kasus uji untuk tag signed-tepercaya (lulus), tag tanpa signature (gagal), tag oleh kunci tak dikenal (gagal), lightweight tag (gagal), dan tag yang tidak ada (gagal).

### Oleh siapa pun secara independen

Dari clone bersih repository:

```bash
git fetch origin tag vX.Y.Z
git -c gpg.ssh.allowedSignersFile=.github/signing-keys/allowed_signers verify-tag vX.Y.Z
# Diharapkan (exit 0):
# Good "git" signature for 68454354+adhitiad@users.noreply.github.com with ED25519 key SHA256:kN/lPfjnopM/A4/ZGB/OH286wdW6unrx2MiWMzowAuA
```

Catatan bootstrap kepercayaan: daftar signer yang dipakai untuk pemeriksaan independen sebaiknya diambil dari clone terautentikasi repository (misalnya `main` yang dilihat melalui GitHub), bukan hanya dari tree yang sama dengan tag yang diverifikasi. CI memakai file dari tree bertag karena di sanalah ia tersedia offline, dan pembuatan tag itu sendiri sudah memerlukan akses push; pemeriksaan independen yang ketat mengambil `allowed_signers` dari ref yang tepercaya secara terpisah lalu menjalankannya terhadap tag mana pun.

## 6. Rotasi dan pencabutan kunci

### Rotasi terjadwal (tanpa kompromi)

1. Buat pasangan kunci baru menurut §3 dan daftarkan public key-nya sebagai baris baru di `allowed_signers`; catat fingerprint dan tanggal berlaku di tabel §2.
2. Daftarkan public key baru di akun GitHub sebagai Signing key.
3. Jadikan kunci baru sebagai `user.signingkey` aktif. Rilis berikutnya ditandatangani kunci baru; verifikasi tetap menerima kunci lama selama barisnya masih terdaftar.
4. Setelah masa transisi yang dinyatakan (cukup satu rilis yang ditandatangani kunci baru), hapus baris kunci lama dalam commit tersendiri yang dinyatakan sebagai pencabutan terjadwal. Tag historis yang ditandatangani kunci lama tetap dapat diverifikasi oleh siapa pun yang mengambil `allowed_signers` versi historis dari riwayat Git.

### Pencabutan karena kompromi

1. Hapus baris kunci yang terkompromi dari `allowed_signers` di `main` dan hapus Signing key yang bersangkutan dari akun GitHub **segera**; umumkan tanggal dan jam pencabutan pada release notes/advisory berikutnya.
2. Bangkitkan kunci baru (§3), daftarkan sebagai signer aktif, dan tandatangani rilis perbaikan berikutnya dengannya. Nomor versi rilis perbaikan adalah nomor baru; jangan pernah menandatangani ulang atau memindah tag yang sudah terbit.
3. Perlakukan tag yang ditandatangani kunci terkompromi **setelah** waktu kompromi yang diketahui sebagai tidak tepercaya, meskipun signature-nya kriptografis valid, sampai dibuktikan sebaliknya. Tabel §2 mencatat jendela berlaku tiap kunci agar adjudikasi berbasis tanggal ini dapat dilakukan dari bukti.

## 7. Status signature tag historis

Tidak ada perubahan terhadap tag historis mana pun dalam kebijakan ini: tidak ada yang dipindah, dibuat ulang, atau ditandatangani ulang. Statusnya, berdasarkan inventarisasi T25.4.0, adalah:

| Versi | Status signature |
|---|---|
| `v0.1.0-alpha.1` | Tidak dapat diverifikasi: tag object tidak tersedia di object store lokal dan ref GitHub sudah tidak ada. Perlakukan sebagai **tidak terverifikasi**. |
| `v0.1.2-rc` | Tag object `96484f9` terverifikasi ada dan **tidak memiliki signature** (`git verify-tag`: no signature found). |
| `v0.1.2` | Tag object `379e228` terverifikasi ada dan **tidak memiliki signature**. |
| `v1.0.0` | Tag object tidak tersedia di object store lokal dan ref GitHub sudah tidak ada. Perlakukan sebagai **tidak terverifikasi** (dan versinya sudah ditarik). |
| `v0.2.5` | Tag object `cf98d2b` terverifikasi ada dan **tidak memiliki signature**. |
| `v0.2.6` dan sesudahnya | Wajib signed annotated tag oleh signer pada §2; status per rilis dibuktikan oleh job CI `Tag signature` pada workflow tag-nya. |

Tag historis tidak boleh diklaim terverifikasi dalam dokumen, release notes, atau komunikasi rilis mana pun.

## 8. Pemetaan terhadap acceptance criteria T25.4.3

- [x] Seluruh release baru menggunakan signed annotated tag — kewajiban pada §4; gerbang CI §5 menolak tag tanpa signature, dan rilis `v0.2.6` menerapkan gerbang ini sebagai rilis pertama sesudah kebijakan.
- [x] Signature tag dapat diverifikasi secara independen — prosedur §5 (perintah untuk clone bersih) yang memakai hanya file repo dan `ssh-keygen`.
- [x] CI mengenali signature valid dan tidak valid — job `Tag signature` di `release.yml` dan `publish-go-module.yml`, teruji dengan kasus signed/unsigned/lightweight/hilang.
- [x] CI menolak signer yang tidak dipercaya — pencocokan fingerprint terhadap turunan `allowed_signers` (§5 langkah 6), teruji dengan kunci tak dikenal.
- [x] Prosedur rotasi dan pencabutan kunci tersedia — §6.
- [x] Tidak ada perubahan diam-diam terhadap tag historis — §7: status historis didokumentasikan apa adanya; tidak ada tag historis yang disentuh.

Satu langkah manual pemilik yang tersisa di luar kemampuan token otomatis adalah pendaftaran public key signer pada akun GitHub sebagai Signing key (§2); langkah ini tidak memengaruhi verifikasi CI maupun verifikasi independen, dan tidak mengubah keabsahan tanda tangan tag mana pun.
