// Package linalg menyediakan kontrak dan primitif aljabar linear Pure Go.
//
// Paket ini adalah boundary khusus linalg: implementasi Pure Go adalah referensi
// kebenaran, dan backend teroptimasi (mis. BLAS/LAPACK) harus lewat kontrak
// eksplisit terpisah tanpa menjadikan CGo dependensi wajib core.
//
// Status: primitif dot/norm/outer/matmul (rank-2 dan batch broadcast)/matvec/
// transpose/diag, Solve, serta faktorisasi LU, Cholesky, QR, SVD, eigen
// simetris, eigen umum via Schur kompleks (real input, complex output), dan
// least squares. Dukungan batched penuh untuk MatMul; operasi faktorisasi
// masih rank-2. Backend BLAS/LAPACK belum dihubungkan.
package linalg
