/* GoTorch C ABI e2e harness v2 (ADR-0024 + ADR-0025).
 *
 * Memverifikasi ABI publik nyata melalui header kontrak src/cabi/gotorch.h:
 * versi ABI, siklus hidup tensor f32/f64, operasi elementwise + matmul vs
 * nilai acuan tangan, broadcasting, dtype mismatch, graph (konstruksi,
 * eksekusi, cache+mutasi, jalur error), dan jalur error handle/limit.
 *
 * Build & run (toolchain dicatat di docs — lihat POLYGLOT_INTEROPERABILITY.md):
 *
 *   go build -tags gotorch_cabi -buildmode=c-shared -o <out>\gotorch_cabi.dll ./cmd/gotorch-cabi
 *   zig cc src\cabi\testdata\e2e\main.c -I src\cabi <out>\gotorch_cabi.dll -o <out>\e2e.exe
 *   <out>\e2e.exe   (library harus satu direktori dengan binary e2e)
 *
 * Linux: gcc (job cabi-export di CI); exit code 0 = semua CHECK lulus.
 * Konkurensi tidak diuji di sini (dicakup tes Go src/cabi + race di Linux CI).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../gotorch.h"

static int failures = 0;

#define CHECK(cond, msg)                              \
  do {                                                \
    if (!(cond)) {                                    \
      printf("FAIL: %s (baris %d)\n", msg, __LINE__);\
      failures++;                                     \
    } else {                                          \
      printf("ok: %s\n", msg);                        \
    }                                                 \
  } while (0)

static int approx(float a, float b, float tol) {
  float scale = fabsf(b) > 1.0f ? fabsf(b) : 1.0f;
  return fabsf(a - b) <= tol * scale;
}

static int approxD(double a, double b, double tol) {
  double scale = fabs(b) > 1.0 ? fabs(b) : 1.0;
  return fabs(a - b) <= tol * scale;
}

static int vec_near(const float *got, const float *want, int n, float tol) {
  for (int i = 0; i < n; i++) {
    if (!approx(got[i], want[i], tol)) return 0;
  }
  return 1;
}

int main(void) {
  /* 1. Versi ABI v2. */
  CHECK(gotorch_abi_version() == GT_ABI_VERSION && GT_ABI_VERSION == 20000,
        "abi version v2");

  /* 2. Siklus hidup tensor f32 + kueri. */
  float xs[4] = {-2.0f, -0.5f, 0.5f, 2.0f};
  float ys[4] = {1.0f, 2.0f, 0.5f, -1.0f};
  int32_t dims1[1] = {4};
  uint64_t tx = gotorch_tensor_from_f32(xs, 4, dims1, 1);
  uint64_t ty = gotorch_tensor_from_f32(ys, 4, dims1, 1);
  CHECK(tx != 0 && ty != 0, "tensor_from_f32");
  CHECK(gotorch_tensor_size(tx) == 4, "tensor_size");
  CHECK(gotorch_tensor_ndim(tx) == 1, "tensor_ndim");
  int32_t shape[4] = {0};
  CHECK(gotorch_tensor_shape(tx, shape, 4) == 1 && shape[0] == 4, "tensor_shape");

  float back[4] = {0};
  CHECK(gotorch_tensor_to_f32(tx, back, 4) == GT_OK, "tensor_to_f32");
  CHECK(memcmp(back, xs, sizeof(xs)) == 0, "round-trip values");

  /* 3. Operasi elementwise f32 vs nilai acuan tangan. */
  float out[4] = {0};
  uint64_t h;

  h = gotorch_add_f32(tx, ty);
  CHECK(h != 0, "add handle");
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){-1.0f, 1.5f, 1.0f, 1.0f}, 4, 1e-5f), "add values");
  gotorch_tensor_free(h);

  h = gotorch_sub_f32(tx, ty);
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){-3.0f, -2.5f, 0.0f, 3.0f}, 4, 1e-5f), "sub values");
  gotorch_tensor_free(h);

  h = gotorch_mul_f32(tx, ty);
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){-2.0f, -1.0f, 0.25f, -2.0f}, 4, 1e-5f), "mul values");
  gotorch_tensor_free(h);

  h = gotorch_div_f32(tx, ty);
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){-2.0f, -0.25f, 1.0f, -2.0f}, 4, 1e-5f), "div values");
  gotorch_tensor_free(h);

  h = gotorch_relu_f32(tx);
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){0.0f, 0.0f, 0.5f, 2.0f}, 4, 1e-5f), "relu values");
  gotorch_tensor_free(h);

  h = gotorch_sigmoid_f32(tx);
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){0.1192029f, 0.3775407f, 0.6224593f, 0.8807971f}, 4, 1e-5f),
          "sigmoid values");
  gotorch_tensor_free(h);

  h = gotorch_tanh_f32(tx);
  CHECK(h != 0 && gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){-0.9640276f, -0.4621172f, 0.4621172f, 0.9640276f}, 4, 1e-5f),
          "tanh values");
  gotorch_tensor_free(h);

  /* 4. MatMul rank-2 f32: [2,3] x [3,2] -> [2,2]. */
  float am[6] = {1, 2, 3, 4, 5, 6};
  float bm[6] = {7, 8, 9, 10, 11, 12};
  int32_t dimsA[2] = {2, 3};
  int32_t dimsB[2] = {3, 2};
  uint64_t ma = gotorch_tensor_from_f32(am, 6, dimsA, 2);
  uint64_t mb = gotorch_tensor_from_f32(bm, 6, dimsB, 2);
  CHECK(ma != 0 && mb != 0, "matmul inputs");
  uint64_t mm = gotorch_matmul_f32(ma, mb);
  CHECK(mm != 0, "matmul handle");
  CHECK(mm != 0 && gotorch_tensor_ndim(mm) == 2 && gotorch_tensor_size(mm) == 4,
        "matmul output shape/size");
  CHECK(mm != 0 && gotorch_tensor_to_f32(mm, out, 4) == GT_OK &&
        vec_near(out, (float[]){58.0f, 64.0f, 139.0f, 154.0f}, 4, 1e-5f), "matmul values");
  gotorch_tensor_free(mm);
  gotorch_tensor_free(ma);
  gotorch_tensor_free(mb);

  /* 5. float64: lifecycle + operasi + sigmoid vs acuan. */
  double xs64[4] = {-2.0, -0.5, 0.5, 2.0};
  double ys64[4] = {1.0, 2.0, 0.5, -1.0};
  uint64_t t64 = gotorch_tensor_from_f64(xs64, 4, dims1, 1);
  uint64_t u64 = gotorch_tensor_from_f64(ys64, 4, dims1, 1);
  CHECK(t64 != 0 && u64 != 0, "tensor_from_f64");
  double back64[4] = {0};
  CHECK(gotorch_tensor_to_f64(t64, back64, 4) == GT_OK, "tensor_to_f64");
  CHECK(memcmp(back64, xs64, sizeof(xs64)) == 0, "f64 round-trip");
  h = gotorch_add_f64(t64, u64);
  CHECK(h != 0 && gotorch_tensor_to_f64(h, back64, 4) == GT_OK &&
        approxD(back64[0], -1.0, 1e-9) && approxD(back64[1], 1.5, 1e-9) &&
        approxD(back64[2], 1.0, 1e-9) && approxD(back64[3], 1.0, 1e-9), "f64 add values");
  gotorch_tensor_free(h);
  h = gotorch_sigmoid_f64(t64);
  int sig_ok = h != 0 && gotorch_tensor_to_f64(h, back64, 4) == GT_OK &&
               approxD(back64[0], 1.0 / (1.0 + exp(2.0)), 1e-9) &&
               approxD(back64[3], 1.0 / (1.0 + exp(-2.0)), 1e-9);
  CHECK(sig_ok, "f64 sigmoid values");
  gotorch_tensor_free(h);
  /* dtype mismatch: to_f32 pada tensor f64 harus GT_ERR_DTYPE_MISMATCH. */
  CHECK(gotorch_tensor_to_f32(t64, out, 4) == GT_ERR_DTYPE_MISMATCH,
        "to_f32 on f64 tensor rejected");
  /* op f32 dengan operand f64 harus gagal (0) tanpa crash. */
  CHECK(gotorch_add_f32(tx, t64) == 0, "f32 op with f64 operand rejected");
  gotorch_tensor_free(t64);
  gotorch_tensor_free(u64);

  /* 6. Broadcasting: [4]+[1] skalar dan [2,4]+[4] baris. */
  float scal[1] = {3.0f};
  int32_t dimsS[1] = {1};
  uint64_t sh = gotorch_tensor_from_f32(scal, 1, dimsS, 1);
  CHECK(sh != 0, "scalar tensor");
  h = gotorch_add_f32(tx, sh);
  CHECK(h != 0 && gotorch_tensor_size(h) == 4 &&
        gotorch_tensor_to_f32(h, out, 4) == GT_OK &&
        vec_near(out, (float[]){1.0f, 2.5f, 3.5f, 5.0f}, 4, 1e-5f), "broadcast scalar add");
  gotorch_tensor_free(h);

  float row3[3] = {0.5f, 1.0f, 1.5f};
  int32_t dimsR3[1] = {3};
  uint64_t rh = gotorch_tensor_from_f32(row3, 3, dimsR3, 1);
  uint64_t mat = gotorch_tensor_from_f32(am, 6, dimsA, 2);
  CHECK(rh != 0 && mat != 0, "broadcast row inputs");
  h = gotorch_add_f32(mat, rh);
  CHECK(h != 0 && gotorch_tensor_ndim(h) == 2 && gotorch_tensor_size(h) == 6 &&
        gotorch_tensor_to_f32(h, out, 6) == GT_OK &&
        vec_near(out, (float[]){1.5f, 3.0f, 4.5f, 4.5f, 6.0f, 7.5f}, 6, 1e-5f),
          "broadcast row add [2,3]+[3]");
  gotorch_tensor_free(h);
  gotorch_tensor_free(rh);
  gotorch_tensor_free(mat);

  /* Shape tidak broadcastable tetap ditolak: [4]+[3]. */
  float three[3] = {1, 2, 3};
  int32_t dims3[1] = {3};
  uint64_t th = gotorch_tensor_from_f32(three, 3, dims3, 1);
  CHECK(th != 0 && gotorch_add_f32(tx, th) == 0, "non-broadcastable shape rejected");
  char errbuf[256] = {0};
  CHECK(gotorch_last_error(errbuf, sizeof(errbuf)) > 0 &&
        strstr(errbuf, "mismatch") != NULL, "last_error mentions mismatch");
  gotorch_tensor_free(th);

  /* 7. Graph: x,y[4] -> add -> relu -> sum -> output; verify + cache + mutasi. */
  uint64_t g = gotorch_graph_new("e2e-graph");
  CHECK(g != 0, "graph_new");
  uint64_t gx = gotorch_graph_add_value(g, GT_DTYPE_FLOAT32, dims1, 1);
  uint64_t gy = gotorch_graph_add_value(g, GT_DTYPE_FLOAT32, dims1, 1);
  CHECK(gx != 0 && gy != 0, "graph_add_value");
  uint64_t gsum = gotorch_graph_add_node(g, GT_OP_ADD,
                                         (const uint64_t[]){gx, gy}, 2);
  CHECK(gsum != 0, "graph_add_node add");
  uint64_t grelu = gotorch_graph_add_node(g, GT_OP_RELU, &gsum, 1);
  CHECK(grelu != 0, "graph_add_node relu");
  uint64_t gtotal = gotorch_graph_add_node(g, GT_OP_SUM, &grelu, 1);
  CHECK(gtotal != 0, "graph_add_node sum");
  uint64_t gout = gotorch_graph_add_node(g, GT_OP_OUTPUT, &gtotal, 1);
  CHECK(gout != 0, "graph_add_node output");

  uint64_t outHandles[1] = {0};
  int32_t rc = gotorch_graph_execute(g,
                                     (const uint64_t[]){gx, gy},
                                     (const uint64_t[]){tx, ty}, 2,
                                     &gout, outHandles, 1);
  CHECK(rc == GT_OK, "graph_execute ok");
  CHECK(rc == GT_OK && outHandles[0] != 0 && gotorch_tensor_size(outHandles[0]) == 1 &&
        gotorch_tensor_to_f32(outHandles[0], out, 1) == GT_OK && approx(out[0], 3.5f, 1e-5f),
        "graph sum value 3.5");
  gotorch_tensor_free(outHandles[0]);

  /* Execute kedua dengan input berbeda (cache plan, binding baru). */
  float zx[4] = {0, 0, 0, 0};
  float zy[4] = {1, 1, 1, 1};
  uint64_t zxh = gotorch_tensor_from_f32(zx, 4, dims1, 1);
  uint64_t zyh = gotorch_tensor_from_f32(zy, 4, dims1, 1);
  rc = gotorch_graph_execute(g,
                             (const uint64_t[]){gx, gy},
                             (const uint64_t[]){zxh, zyh}, 2,
                             &gout, outHandles, 1);
  CHECK(rc == GT_OK && outHandles[0] != 0 &&
        gotorch_tensor_to_f32(outHandles[0], out, 1) == GT_OK && approx(out[0], 4.0f, 1e-5f),
        "graph execute new inputs = 4");
  gotorch_tensor_free(outHandles[0]);
  gotorch_tensor_free(zxh);
  gotorch_tensor_free(zyh);

  /* Mutasi pasca-eksekusi: tambah output relu -> recompile -> dua output. */
  uint64_t gout2 = gotorch_graph_add_node(g, GT_OP_OUTPUT, &grelu, 1);
  CHECK(gout2 != 0, "graph_add_node mutation");
  uint64_t outHandles2[2] = {0, 0};
  rc = gotorch_graph_execute(g,
                             (const uint64_t[]){gx, gy},
                             (const uint64_t[]){tx, ty}, 2,
                             (const uint64_t[]){gout, gout2}, outHandles2, 2);
  CHECK(rc == GT_OK && outHandles2[0] != 0 && outHandles2[1] != 0,
        "graph execute after mutation");
  CHECK(rc == GT_OK && outHandles2[0] != 0 &&
        gotorch_tensor_to_f32(outHandles2[0], out, 1) == GT_OK && approx(out[0], 3.5f, 1e-5f) &&
        gotorch_tensor_size(outHandles2[1]) == 4,
        "graph mutation outputs correct");
  gotorch_tensor_free(outHandles2[0]);
  gotorch_tensor_free(outHandles2[1]);

  /* Jalur error graph. */
  CHECK(gotorch_graph_add_node(g, 77, NULL, 0) == 0, "unknown graph op code rejected");
  CHECK(gotorch_graph_execute(g, (const uint64_t[]){gx}, (const uint64_t[]){tx}, 1,
                              &gout, outHandles, 1) == GT_ERR_INVALID_ARGUMENT,
        "unbound graph input rejected");
  CHECK(gotorch_tensor_free(gx) == GT_ERR_INVALID_ARGUMENT,
        "graph value handle not directly freeable");
  CHECK(gotorch_graph_free(g) == GT_OK, "graph_free");
  CHECK(gotorch_graph_execute(g, (const uint64_t[]){gx, gy}, (const uint64_t[]){tx, ty}, 2,
                              &gout, outHandles, 1) == GT_ERR_INVALID_HANDLE,
        "execute after graph free rejected");
  CHECK(gotorch_tensor_size(gout) == GT_ERR_INVALID_HANDLE,
        "graph value after free rejected");
  gotorch_tensor_free(tx);
  gotorch_tensor_free(ty);

  /* 8. Jalur error handle/limit (pola v1). */
  CHECK(gotorch_tensor_free(0) == GT_ERR_INVALID_HANDLE, "free null handle");
  CHECK(gotorch_add_f32(999999, 999999) == 0, "op unknown handle returns 0");
  CHECK(gotorch_last_error(errbuf, sizeof(errbuf)) > 0 &&
        strstr(errbuf, "handle") != NULL, "last_error mentions handle");
  CHECK(gotorch_tensor_from_f32(xs, GT_MAX_TENSOR_ELEMENTS + 1, dims1, 1) == 0,
        "size limit rejects oversize count");
  CHECK(gotorch_tensor_from_f32(xs, 4, dims1, 0) == 0, "ndim 0 rejected");
  CHECK(gotorch_tensor_from_f32(xs, 4, dims1, GT_MAX_SHAPE_RANK + 1) == 0,
        "ndim > rank rejected");
  CHECK(gotorch_tensor_from_f32(NULL, 4, dims1, 1) == 0, "null data rejected");

  /* Double-free: handle yang sama dibebaskan dua kali. */
  h = gotorch_add_f32(tx, ty); /* tx/ty sudah free: harus 0 */
  CHECK(h == 0, "op on freed tensors returns 0");
  h = gotorch_tensor_from_f32(xs, 4, dims1, 1);
  CHECK(h != 0, "handle for double-free test");
  CHECK(gotorch_tensor_free(h) == GT_OK, "first free ok");
  CHECK(gotorch_tensor_free(h) == GT_ERR_INVALID_HANDLE, "double free rejected");

  /* Truncation last_error: buffer kecil + terminator NUL. */
  char small[8] = {0};
  int nwritten = gotorch_last_error(small, (int32_t)sizeof(small));
  CHECK(nwritten == (int32_t)sizeof(small) - 1 && small[sizeof(small) - 1] == '\0',
        "last_error truncates with NUL");
  CHECK(gotorch_last_error(NULL, 16) == GT_ERR_INVALID_ARGUMENT, "last_error null buffer");

  if (failures == 0) {
    printf("E2E PASS: semua CHECK lulus\n");
    return 0;
  }
  printf("E2E FAIL: %d CHECK gagal\n", failures);
  return 1;
}