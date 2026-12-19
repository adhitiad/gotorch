/* GoTorch flat C ABI v2 — stable consumer contract (ADR-0024 + ADR-0025).
 *
 * Build the shared library (requires a cgo C toolchain; the GoTorch core
 * itself stays zero-CGO):
 *
 *   go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
 *
 * v2 surface: float32 + float64 tensors, broadcasting elementwise ops, and
 * graph construction/execution with a per-graph compile cache. v1 (float32,
 * identical shapes only, no graphs) was never released; v2 replaces it at
 * first ship (ADR-0025).
 *
 * Conventions:
 *  - Functions returning uint64_t are opaque handles (tensor, graph, or
 *    graph value); 0 means failure — call gotorch_last_error for details.
 *  - Functions returning int32_t/int64_t return GT_OK (0) or a negative
 *    GT_ERR_* code. Count-returning variants (ndim/shape/size) return a
 *    positive value on success and a negative code otherwise.
 *  - Every non-zero handle MUST be freed exactly once with
 *    gotorch_tensor_free (tensors and graphs) — graph values are freed
 *    automatically with their graph and reject direct free. Handles are
 *    never freed by GoTorch on its own.
 *  - All buffers are caller-owned and copied across the boundary; graph
 *    execute borrows input tensors for the duration of the synchronous call
 *    (they must outlive the call) and returns freshly allocated output
 *    tensors owned by the caller. Intermediate produced tensors are closed
 *    internally after extraction.
 *  - Thread-safe for concurrent calls from multiple threads: the handle
 *    table is mutex-guarded; executes on ONE graph handle are serialized
 *    internally, distinct graphs may execute concurrently. v2 calls are
 *    synchronous: no cancellation or timeout (a call runs to completion).
 *  - Elementwise binary ops follow the compute broadcast contract:
 *    right-aligned shapes, every dimension equal or one of them 1; the
 *    output shape is the broadcast result. Unary ops and matmul are
 *    shape-preserving / strictly rank-2. Division by zero follows IEEE-754
 *    (Inf/NaN), not an error.
 *  - Graph ops come from the closed GT_OP_* set; node/value counts and
 *    name length are bounded before allocation. Execution binds caller
 *    tensor handles to graph inputs (dtype and shape must match the
 *    declared value); every producerless value must be bound. Compile and
 *    execution errors return GT_ERR_BACKEND with the message in
 *    gotorch_last_error.
 *  - Inputs from C are untrusted: element counts, ranks, dimensions, array
 *    counts, and names are validated before any allocation
 *    (GT_ERR_SIZE_LIMIT / GT_ERR_INVALID_ARGUMENT).
 *  - A panic inside GoTorch never crosses the ABI: it becomes GT_ERR_PANIC
 *    with the recovered value recorded as the last error.
 */
#ifndef GOTORCH_H
#define GOTORCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Packed ABI version: major*10000 + minor*100 + patch. v2.0.0 = 20000.
 * Within major version 2 changes are additive only. */
#define GT_ABI_VERSION 20000

#define GT_MAX_TENSOR_ELEMENTS ((int64_t)1 << 28)
#define GT_MAX_SHAPE_RANK 32
#define GT_MAX_ERROR_BUF ((int32_t)1 << 20)
#define GT_MAX_GRAPH_NAME_BYTES ((int32_t)1024)
#define GT_MAX_GRAPH_NODES ((int32_t)100000)
#define GT_MAX_GRAPH_VALUES ((int32_t)200000)

enum {
  GT_OK = 0,
  GT_ERR_INVALID_ARGUMENT = -1,
  GT_ERR_INVALID_HANDLE = -2,
  GT_ERR_SIZE_LIMIT = -3,
  GT_ERR_SHAPE_MISMATCH = -4,
  GT_ERR_UNSUPPORTED = -5,
  GT_ERR_BACKEND = -6,
  GT_ERR_PANIC = -7,
  GT_ERR_INTERNAL = -8,
  GT_ERR_DTYPE_MISMATCH = -9
};

/* Graph value dtype codes. v2 supports float32 and float64 only. */
enum {
  GT_DTYPE_FLOAT32 = 0,
  GT_DTYPE_FLOAT64 = 1
};

/* Closed graph op-code set (v2). GT_OP_OUTPUT marks a graph output: the
 * value handle it returns is used in gotorch_graph_execute out_values.
 * GT_OP_SUM / GT_OP_MEAN reduce all elements to a scalar. */
enum {
  GT_OP_ADD = 1,
  GT_OP_SUB = 2,
  GT_OP_MUL = 3,
  GT_OP_DIV = 4,
  GT_OP_MATMUL = 5,
  GT_OP_RELU = 6,
  GT_OP_SIGMOID = 7,
  GT_OP_TANH = 8,
  GT_OP_EXP = 9,
  GT_OP_LOG = 10,
  GT_OP_SQRT = 11,
  GT_OP_SUM = 12,
  GT_OP_MEAN = 13,
  GT_OP_OUTPUT = 99
};

/* Returns the packed ABI version (GT_ABI_VERSION). */
int32_t gotorch_abi_version(void);

/* Copies the last error message into buf (at most cap-1 bytes plus a NUL
 * terminator when cap >= 1). Returns the number of bytes written excluding
 * the terminator, or a negative GT_ERR_* code. Pass cap=0 to query nothing. */
int32_t gotorch_last_error(char *buf, int32_t cap);

/* --- Tensor lifecycle -------------------------------------------------- */

/* Creates a tensor by copying n elements from data with the given
 * rank/shape. Returns a handle (0 on failure). The caller keeps ownership
 * of data and may reuse it immediately. */
uint64_t gotorch_tensor_from_f32(const float *data, int64_t n,
                                const int32_t *dims, int32_t ndim);
uint64_t gotorch_tensor_from_f64(const double *data, int64_t n,
                                 const int32_t *dims, int32_t ndim);

/* Frees the tensor or graph behind handle. GT_OK on success;
 * GT_ERR_INVALID_HANDLE for null/unknown/already-freed handles,
 * GT_ERR_INVALID_ARGUMENT for graph-value handles (freed with their graph).
 * Never crashes. */
int32_t gotorch_tensor_free(uint64_t handle);

/* Copies tensor contents into out (caller buffer of at least
 * gotorch_tensor_size(handle) elements). GT_ERR_DTYPE_MISMATCH when the
 * tensor dtype differs from the function's dtype. GT_OK on success. */
int32_t gotorch_tensor_to_f32(uint64_t handle, float *out, int64_t cap);
int32_t gotorch_tensor_to_f64(uint64_t handle, double *out, int64_t cap);

/* Dtype-agnostic queries: rank (>= 1) / shape copy / element count (>= 1),
 * or a negative GT_ERR_* code. */
int32_t gotorch_tensor_ndim(uint64_t handle);
int32_t gotorch_tensor_shape(uint64_t handle, int32_t *dims, int32_t cap);
int64_t gotorch_tensor_size(uint64_t handle);

/* --- Elementwise and matmul ops ---------------------------------------- */
/* Each returns a new tensor handle (0 on failure); inputs are never
 * modified. Binary ops broadcast per the contract above. MatMul requires
 * rank-2 [M,K] x [K,N]. Dtype mismatch returns 0 (see gotorch_last_error). */
uint64_t gotorch_add_f32(uint64_t a, uint64_t b);
uint64_t gotorch_sub_f32(uint64_t a, uint64_t b);
uint64_t gotorch_mul_f32(uint64_t a, uint64_t b);
uint64_t gotorch_div_f32(uint64_t a, uint64_t b);
uint64_t gotorch_relu_f32(uint64_t a);
uint64_t gotorch_sigmoid_f32(uint64_t a);
uint64_t gotorch_tanh_f32(uint64_t a);
uint64_t gotorch_matmul_f32(uint64_t a, uint64_t b);

uint64_t gotorch_add_f64(uint64_t a, uint64_t b);
uint64_t gotorch_sub_f64(uint64_t a, uint64_t b);
uint64_t gotorch_mul_f64(uint64_t a, uint64_t b);
uint64_t gotorch_div_f64(uint64_t a, uint64_t b);
uint64_t gotorch_relu_f64(uint64_t a);
uint64_t gotorch_sigmoid_f64(uint64_t a);
uint64_t gotorch_tanh_f64(uint64_t a);
uint64_t gotorch_matmul_f64(uint64_t a, uint64_t b);

/* --- Graph construction and execution ---------------------------------- */

/* Creates a graph (name: valid NUL-terminated C string, at most
 * GT_MAX_GRAPH_NAME_BYTES bytes). Returns a graph handle (0 on failure). */
uint64_t gotorch_graph_new(const char *name);

/* Declares a graph value with the given dtype code and shape. Producerless
 * values are graph inputs bound at execute time. Returns a value handle
 * (0 on failure). Value handles die with their graph. */
uint64_t gotorch_graph_add_value(uint64_t graph, int32_t dtype_code,
                                 const int32_t *dims, int32_t ndim);

/* Appends one node from the closed GT_OP_* set and returns the node's
 * single output value handle (0 on failure). in_values are value handles of
 * the SAME graph (arity is validated by the compiler IR). GT_OP_OUTPUT takes
 * one value and marks it as a graph output. Mutating a graph after execute
 * invalidates the compile cache (next execute recompiles). */
uint64_t gotorch_graph_add_node(uint64_t graph, int32_t op_code,
                                const uint64_t *in_values, int32_t n);

/* Executes the graph: binds in_tensors[i] (tensor handles) to in_values[i]
 * (graph input value handles; dtype and shape must match the declaration),
 * runs the compiled plan (cached per graph; first execute compiles), and
 * writes one freshly allocated tensor handle per out_values[j] entry into
 * out_handles (caller buffer of at least n_out uint64). Requested outputs
 * must be produced values (typically GT_OP_OUTPUT results). GT_OK on
 * success; GT_ERR_BACKEND for compile/execution errors; binding mismatches
 * return GT_ERR_DTYPE_MISMATCH / GT_ERR_SHAPE_MISMATCH /
 * GT_ERR_INVALID_ARGUMENT. Intermediate tensors are closed internally. */
int32_t gotorch_graph_execute(uint64_t graph,
                              const uint64_t *in_values,
                              const uint64_t *in_tensors, int32_t n_in,
                              const uint64_t *out_values,
                              uint64_t *out_handles, int32_t n_out);

/* Frees the graph: closes the cached executor/registry and invalidates all
 * of its value handles (later use returns GT_ERR_INVALID_HANDLE). */
int32_t gotorch_graph_free(uint64_t graph);

#ifdef __cplusplus
}
#endif

#endif /* GOTORCH_H */