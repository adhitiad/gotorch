// Package gotorch adalah titik masuk root modul untuk framework GoTorch.
//
// Paket framework yang dapat digunakan ulang berada di bawah
// github.com/adhitiad/gotorch/src. Rilis v0.2.6 mencakup fondasi P0-P13
// yang terdokumentasi: tensor, autograd, compute CPU, scheduler/memory,
// neural network, data, compiler, training/inference, quantization,
// distributed, dan interop. Dukungan accelerator GPU/TPU/NPU bersifat
// opsional/eksperimental sesuai matriks dukungan yang dipublikasikan;
// lihat docs/public/guides/KNOWN_LIMITATIONS.md dan CHANGELOG.md untuk
// batas dukungan dan keterbatasan yang diketahui.
package gotorch

// Version is the semantic version of the source release represented by this commit.
const Version = "0.2.7-rc.1"
