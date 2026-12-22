/* C ABI for MLX. Generated Java bindings come from this header only. */
#ifndef MLX_JAVACPP_H
#define MLX_JAVACPP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlx_array mlx_array;
typedef struct mlx_handle mlx_handle;

typedef struct mlx_error {
  char message[512];
  int32_t code;
} mlx_error;

typedef enum mlx_dtype_code {
  MLX_DTYPE_BOOL = 0,
  MLX_DTYPE_UINT8 = 1,
  MLX_DTYPE_UINT16 = 2,
  MLX_DTYPE_UINT32 = 3,
  MLX_DTYPE_UINT64 = 4,
  MLX_DTYPE_INT8 = 5,
  MLX_DTYPE_INT16 = 6,
  MLX_DTYPE_INT32 = 7,
  MLX_DTYPE_INT64 = 8,
  MLX_DTYPE_FLOAT16 = 9,
  MLX_DTYPE_FLOAT32 = 10,
  MLX_DTYPE_FLOAT64 = 11,
  MLX_DTYPE_BFLOAT16 = 12,
  MLX_DTYPE_COMPLEX64 = 13
} mlx_dtype_code;

typedef enum mlx_device_type { MLX_DEVICE_CPU = 0, MLX_DEVICE_GPU = 1 } mlx_device_type;

typedef enum mlx_compile_mode {
  MLX_COMPILE_DISABLED = 0,
  MLX_COMPILE_NO_SIMPLIFY = 1,
  MLX_COMPILE_NO_FUSE = 2,
  MLX_COMPILE_ENABLED = 3
} mlx_compile_mode;

typedef enum mlx_fft_norm {
  MLX_FFT_BACKWARD = 0,
  MLX_FFT_ORTHO = 1,
  MLX_FFT_FORWARD = 2
} mlx_fft_norm;

const char* mlx_version_string(void);

mlx_array* mlx_array_from_data(const void* data, const int32_t* dims, int32_t ndim,
                               int32_t dtype, mlx_error* err);
mlx_array* mlx_array_copy_data(const void* data, const int32_t* dims, int32_t ndim,
                               int32_t dtype, mlx_error* err);
mlx_array* mlx_array_from_scalar_double(double value, int32_t dtype, mlx_error* err);
mlx_array* mlx_array_clone(const mlx_array* a, mlx_error* err);
void mlx_array_free(mlx_array* a);
void mlx_handle_free(mlx_handle* h);

int32_t mlx_array_ndim(const mlx_array* a);
int32_t mlx_array_dtype(const mlx_array* a);
size_t mlx_array_size(const mlx_array* a);
size_t mlx_array_itemsize(const mlx_array* a);
size_t mlx_array_nbytes(const mlx_array* a);
int32_t mlx_array_dim(const mlx_array* a, int32_t dim, mlx_error* err);
int64_t mlx_array_stride(const mlx_array* a, int32_t dim, mlx_error* err);
int32_t mlx_array_device_type(const mlx_array* a);
int32_t mlx_array_device_index(const mlx_array* a);
uint64_t mlx_array_id(const mlx_array* a);
size_t mlx_array_copy_shape(const mlx_array* a, int32_t* dims, size_t capacity);
int32_t mlx_array_eval(mlx_array* a, mlx_error* err);
int32_t mlx_array_copy_bytes(const mlx_array* a, void* dst, size_t bytes, mlx_error* err);
double mlx_array_item_double(const mlx_array* a, mlx_error* err);

mlx_array* mlx_op_arange(double start, double stop, double step, int32_t dtype,
                         int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_linspace(double start, double stop, int32_t num,
                           int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_full(const int32_t* dims, int32_t ndim, double value, int32_t dtype,
                       int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_zeros(const int32_t* dims, int32_t ndim, int32_t dtype,
                        int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_ones(const int32_t* dims, int32_t ndim, int32_t dtype,
                       int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_eye(int32_t n, int32_t m, int32_t k, int32_t dtype,
                      int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_astype(const mlx_array* a, int32_t dtype, int32_t dev, int32_t idx, mlx_error* err);

#define MLX_DECL_UNARY(name) \
  mlx_array* name(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err);
MLX_DECL_UNARY(mlx_op_copy)
MLX_DECL_UNARY(mlx_op_zeros_like)
MLX_DECL_UNARY(mlx_op_ones_like)
MLX_DECL_UNARY(mlx_op_negative)
MLX_DECL_UNARY(mlx_op_abs)
MLX_DECL_UNARY(mlx_op_sign)
MLX_DECL_UNARY(mlx_op_logical_not)
MLX_DECL_UNARY(mlx_op_reciprocal)
MLX_DECL_UNARY(mlx_op_floor)
MLX_DECL_UNARY(mlx_op_ceil)
MLX_DECL_UNARY(mlx_op_trunc)
MLX_DECL_UNARY(mlx_op_square)
MLX_DECL_UNARY(mlx_op_exp)
MLX_DECL_UNARY(mlx_op_log)
MLX_DECL_UNARY(mlx_op_log2)
MLX_DECL_UNARY(mlx_op_log10)
MLX_DECL_UNARY(mlx_op_log1p)
MLX_DECL_UNARY(mlx_op_sigmoid)
MLX_DECL_UNARY(mlx_op_sin)
MLX_DECL_UNARY(mlx_op_cos)
MLX_DECL_UNARY(mlx_op_tan)
MLX_DECL_UNARY(mlx_op_sinh)
MLX_DECL_UNARY(mlx_op_cosh)
MLX_DECL_UNARY(mlx_op_tanh)
MLX_DECL_UNARY(mlx_op_sqrt)
MLX_DECL_UNARY(mlx_op_rsqrt)
MLX_DECL_UNARY(mlx_op_stop_gradient)
MLX_DECL_UNARY(mlx_op_conjugate)
MLX_DECL_UNARY(mlx_op_real)
MLX_DECL_UNARY(mlx_op_imag)
MLX_DECL_UNARY(mlx_op_bitwise_invert)
MLX_DECL_UNARY(mlx_op_squeeze)
MLX_DECL_UNARY(mlx_fft_fftshift)
MLX_DECL_UNARY(mlx_fft_ifftshift)
#undef MLX_DECL_UNARY

#define MLX_DECL_BINARY(name) \
  mlx_array* name(const mlx_array* a, const mlx_array* b, int32_t dev, int32_t idx, mlx_error* err);
MLX_DECL_BINARY(mlx_op_add)
MLX_DECL_BINARY(mlx_op_subtract)
MLX_DECL_BINARY(mlx_op_multiply)
MLX_DECL_BINARY(mlx_op_divide)
MLX_DECL_BINARY(mlx_op_remainder)
MLX_DECL_BINARY(mlx_op_maximum)
MLX_DECL_BINARY(mlx_op_minimum)
MLX_DECL_BINARY(mlx_op_power)
MLX_DECL_BINARY(mlx_op_equal)
MLX_DECL_BINARY(mlx_op_not_equal)
MLX_DECL_BINARY(mlx_op_greater)
MLX_DECL_BINARY(mlx_op_less)
MLX_DECL_BINARY(mlx_op_greater_equal)
MLX_DECL_BINARY(mlx_op_less_equal)
MLX_DECL_BINARY(mlx_op_logical_and)
MLX_DECL_BINARY(mlx_op_logical_or)
MLX_DECL_BINARY(mlx_op_matmul)
MLX_DECL_BINARY(mlx_op_arctan2)
MLX_DECL_BINARY(mlx_op_logaddexp)
MLX_DECL_BINARY(mlx_op_bitwise_and)
MLX_DECL_BINARY(mlx_op_bitwise_or)
MLX_DECL_BINARY(mlx_op_bitwise_xor)
MLX_DECL_BINARY(mlx_op_left_shift)
MLX_DECL_BINARY(mlx_op_right_shift)
#undef MLX_DECL_BINARY

mlx_array* mlx_op_multiply_scalar(const mlx_array* a, double value,
                                  int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_add_scalar(const mlx_array* a, double value,
                            int32_t dev, int32_t idx, mlx_error* err);

mlx_array* mlx_op_reshape(const mlx_array* a, const int32_t* dims, int32_t ndim,
                          int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_transpose(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_transpose_axes(const mlx_array* a, const int32_t* axes, int32_t n, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_flatten(const mlx_array* a, int32_t start, int32_t end,
                          int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_squeeze_axis(const mlx_array* a, int32_t axis, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_expand_dims(const mlx_array* a, int32_t axis, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_slice(const mlx_array* a, const int32_t* starts, const int32_t* ends,
                        const int32_t* strides, int32_t ndim, int32_t dev, int32_t idx,
                        mlx_error* err);
mlx_array* mlx_op_take(const mlx_array* a, const mlx_array* indices, int32_t axis,
                       int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_concatenate(mlx_array** arrays, int32_t count, int32_t axis,
                              int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_concatenate_3(const mlx_array* a, const mlx_array* b, const mlx_array* c,
                                int32_t axis, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_stack(mlx_array** arrays, int32_t count, int32_t axis,
                        int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_where(const mlx_array* cond, const mlx_array* a, const mlx_array* b,
                        int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_softmax_axis(const mlx_array* a, int32_t axis, int32_t precise,
                               int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_softmax(const mlx_array* a, int32_t precise, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_sum_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                           int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_sum(const mlx_array* a, int32_t keepdims, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_mean_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                            int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_max_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                           int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_min_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                           int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_argmax(const mlx_array* a, int32_t axis, int32_t keepdims,
                         int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_argmin(const mlx_array* a, int32_t axis, int32_t keepdims,
                         int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_op_topk(const mlx_array* a, int32_t k, int32_t axis,
                       int32_t dev, int32_t idx, mlx_error* err);

mlx_array* mlx_fast_rms_norm(const mlx_array* x, const mlx_array* weight, float eps,
                             int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_fast_layer_norm(const mlx_array* x, const mlx_array* weight,
                               const mlx_array* bias, float eps,
                               int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_fast_rope(const mlx_array* x, int32_t dims, int32_t traditional,
                         float base, float scale, int32_t offset,
                         int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_fast_sdpa(const mlx_array* q, const mlx_array* k, const mlx_array* v,
                         float scale, int32_t window_size, const char* mask_mode,
                         const mlx_array* mask, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_einsum(const char* subscripts, mlx_array** arrays, int32_t count,
                      int32_t dev, int32_t idx, mlx_error* err);

// Convert an int32 tensor to a Java int array without requiring the caller to
// know the tensor shape. Used for sampled token ids and argmax results.
int32_t mlx_array_copy_int32(const mlx_array* a, int32_t* dst, int32_t capacity,
                             mlx_error* err);

mlx_array* mlx_random_key(uint64_t seed, mlx_error* err);
void mlx_random_seed(uint64_t seed);
mlx_array* mlx_random_uniform(const mlx_array* key, const int32_t* dims, int32_t ndim,
                              int32_t dtype, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_random_normal(const mlx_array* key, const int32_t* dims, int32_t ndim,
                             int32_t dtype, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_random_randint(const mlx_array* key, int32_t low, int32_t high,
                              const int32_t* dims, int32_t ndim, int32_t dtype,
                              int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_random_categorical(const mlx_array* key, const mlx_array* a, int32_t axis,
                                  int32_t dev, int32_t idx, mlx_error* err);

mlx_array* mlx_fft_fftn(const mlx_array* a, const int32_t* axes, int32_t naxes,
                        int32_t norm, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_fft_ifftn(const mlx_array* a, const int32_t* axes, int32_t naxes,
                         int32_t norm, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_fft_fftfreq(int32_t n, double d, int32_t dtype,
                           int32_t dev, int32_t idx, mlx_error* err);

mlx_array* mlx_linalg_norm(const mlx_array* a, const int32_t* axes, int32_t naxes,
                           int32_t keepdims, double ord, int32_t dev, int32_t idx,
                           mlx_error* err);
mlx_array* mlx_linalg_inv(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_linalg_det(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err);
mlx_array* mlx_linalg_solve(const mlx_array* a, const mlx_array* b,
                            int32_t dev, int32_t idx, mlx_error* err);

int32_t mlx_transforms_eval(mlx_array** arrays, int32_t count, mlx_error* err);
int32_t mlx_transforms_async_eval(mlx_array** arrays, int32_t count, mlx_error* err);
void mlx_compile_disable(void);
void mlx_compile_enable(void);
void mlx_compile_set_mode(int32_t mode);

size_t mlx_memory_active(void);
size_t mlx_memory_peak(void);
size_t mlx_memory_cache(void);
size_t mlx_memory_limit(size_t limit);
size_t mlx_memory_get_limit(void);
size_t mlx_memory_cache_limit(size_t limit);
void mlx_memory_clear_cache(void);
void mlx_memory_reset_peak(void);

int32_t mlx_io_save(const char* file, const mlx_array* a, mlx_error* err);
mlx_array* mlx_io_load(const char* file, int32_t dev, int32_t idx, mlx_error* err);
int32_t mlx_io_num_tensors(const char* file, mlx_error* err);
int32_t mlx_io_tensor_names(const char* file, char* names, size_t names_bytes, mlx_error* err);
mlx_array* mlx_io_load_safetensors(const char* file, const char* name,
                                   int32_t dev, int32_t idx, mlx_error* err);

mlx_handle* mlx_io_load_safetensors_bundle(const char* file, int32_t dev,
                                           int32_t idx, mlx_error* err);
int32_t mlx_io_bundle_has(const mlx_handle* bundle, const char* name);
mlx_array* mlx_io_bundle_get(const mlx_handle* bundle, const char* name,
                             int32_t dev, int32_t idx, mlx_error* err);
size_t mlx_io_bundle_size(const mlx_handle* bundle);

mlx_handle* mlx_handle_from_array(const mlx_array* a, mlx_error* err);
mlx_array* mlx_handle_array(const mlx_handle* h, mlx_error* err);

#ifdef __cplusplus
}
#endif

#endif
