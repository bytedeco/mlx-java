// C ABI shim for MLX. Keep all exported names C linked and all exception
// boundaries inside this file so JavaCPP only parses POD types.
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/array.h>
#include <mlx/compile.h>
#include <mlx/device.h>
#include <mlx/einsum.h>
#include <mlx/fft.h>
#include <mlx/fast.h>
#include <mlx/io.h>
#include <mlx/linalg.h>
#include <mlx/memory.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/scheduler.h>
#include <mlx/random.h>
#include <mlx/stream.h>
#include <mlx/transforms.h>
#include <mlx/utils.h>

using namespace mlx::core;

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


static void mlx_set_error(mlx_error* err, int32_t code, const char* msg) {
  if (err == nullptr) return;
  err->code = code;
  std::strncpy(err->message, msg == nullptr ? "unknown error" : msg, sizeof(err->message) - 1);
  err->message[sizeof(err->message) - 1] = '\0';
}

template <typename F>
static int32_t mlx_try(mlx_error* err, F&& fn) {
  mlx_set_error(err, 0, "");
  try {
    fn();
    return 0;
  } catch (const std::exception& e) {
    mlx_set_error(err, 1, e.what());
    return -1;
  } catch (...) {
    mlx_set_error(err, 2, "unknown C++ exception");
    return -1;
  }
}

static Dtype mlx_to_dtype(int32_t dtype) {
  switch (static_cast<mlx_dtype_code>(dtype)) {
    case MLX_DTYPE_BOOL: return bool_;
    case MLX_DTYPE_UINT8: return uint8;
    case MLX_DTYPE_UINT16: return uint16;
    case MLX_DTYPE_UINT32: return uint32;
    case MLX_DTYPE_UINT64: return uint64;
    case MLX_DTYPE_INT8: return int8;
    case MLX_DTYPE_INT16: return int16;
    case MLX_DTYPE_INT32: return int32;
    case MLX_DTYPE_INT64: return int64;
    case MLX_DTYPE_FLOAT16: return float16;
    case MLX_DTYPE_FLOAT64: return float64;
    case MLX_DTYPE_BFLOAT16: return bfloat16;
    case MLX_DTYPE_COMPLEX64: return complex64;
    case MLX_DTYPE_FLOAT32:
    default: return float32;
  }
}

static Stream mlx_to_stream(int32_t device_type, int32_t device_index) {
  Device dev(static_cast<Device::DeviceType>(device_type), device_index);
  return default_stream(dev);
}

static Shape mlx_to_shape(const int32_t* dims, int32_t ndim) {
  Shape shape;
  for (int32_t i = 0; i < ndim; ++i) shape.push_back(dims[i]);
  return shape;
}

static std::vector<int> mlx_to_ints(const int32_t* values, int32_t count) {
  return std::vector<int>(values, values + count);
}

static std::string mlx_to_string(const char* value) {
  return value == nullptr ? std::string() : std::string(value);
}

struct mlx_array {
  array value;
  explicit mlx_array(array v) : value(std::move(v)) {}
};

struct mlx_handle {
  std::optional<array> value;
  std::unordered_map<std::string, array> bundle;
  explicit mlx_handle(array v) : value(std::move(v)) {}
  mlx_handle() = default;
};

static array& mlx_ref(mlx_array* a) {
  if (a == nullptr) throw std::invalid_argument("null mlx_array");
  return a->value;
}

static const array& mlx_cref(const mlx_array* a) {
  if (a == nullptr) throw std::invalid_argument("null mlx_array");
  return a->value;
}

static std::vector<array> mlx_unwrap(mlx_array** arrays, int32_t count) {
  std::vector<array> out;
  out.reserve(count);
  for (int32_t i = 0; i < count; ++i) out.push_back(mlx_cref(arrays[i]));
  return out;
}

static mlx_array* mlx_wrap(array a) { return new mlx_array(std::move(a)); }

extern "C" {

const char* mlx_version_string() { return version(); }

// ---- lifecycle and introspection ----

mlx_array* mlx_array_from_data(
    const void* data, const int32_t* dims, int32_t ndim, int32_t dtype, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(array(const_cast<void*>(data), mlx_to_shape(dims, ndim),
                         mlx_to_dtype(dtype), [](void*) {}));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_array_copy_data(
    const void* data, const int32_t* dims, int32_t ndim, int32_t dtype, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    size_t count = 1;
    for (int32_t i = 0; i < ndim; ++i) count *= static_cast<size_t>(dims[i]);
    size_t bytes = count * size_of(mlx_to_dtype(dtype));
    void* copy = ::operator new(bytes);
    std::memcpy(copy, data, bytes);
    out = mlx_wrap(array(copy, mlx_to_shape(dims, ndim), mlx_to_dtype(dtype),
                         [](void* p) { ::operator delete(p); }));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_array_from_scalar_double(double value, int32_t dtype, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    Dtype dt = mlx_to_dtype(dtype);
    switch (static_cast<mlx_dtype_code>(dtype)) {
      case MLX_DTYPE_BOOL: out = mlx_wrap(array(static_cast<bool>(value), dt)); break;
      case MLX_DTYPE_UINT8: out = mlx_wrap(array(static_cast<uint8_t>(value), dt)); break;
      case MLX_DTYPE_UINT16: out = mlx_wrap(array(static_cast<uint16_t>(value), dt)); break;
      case MLX_DTYPE_UINT32: out = mlx_wrap(array(static_cast<uint32_t>(value), dt)); break;
      case MLX_DTYPE_UINT64: out = mlx_wrap(array(static_cast<uint64_t>(value), dt)); break;
      case MLX_DTYPE_INT8: out = mlx_wrap(array(static_cast<int8_t>(value), dt)); break;
      case MLX_DTYPE_INT16: out = mlx_wrap(array(static_cast<int16_t>(value), dt)); break;
      case MLX_DTYPE_INT32: out = mlx_wrap(array(static_cast<int32_t>(value), dt)); break;
      case MLX_DTYPE_INT64: out = mlx_wrap(array(static_cast<int64_t>(value), dt)); break;
      case MLX_DTYPE_FLOAT16: out = mlx_wrap(array(static_cast<float16_t>(value), dt)); break;
      case MLX_DTYPE_FLOAT64: out = mlx_wrap(array(static_cast<double>(value), dt)); break;
      case MLX_DTYPE_BFLOAT16: out = mlx_wrap(array(static_cast<bfloat16_t>(value), dt)); break;
      case MLX_DTYPE_COMPLEX64: out = mlx_wrap(array(complex64_t(static_cast<float>(value)), dt)); break;
      case MLX_DTYPE_FLOAT32:
      default: out = mlx_wrap(array(static_cast<float>(value), dt)); break;
    }
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_array_clone(const mlx_array* a, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(array(mlx_cref(a))); });
  return rc == 0 ? out : nullptr;
}

void mlx_array_free(mlx_array* a) { delete a; }
void mlx_handle_free(mlx_handle* h) { delete h; }

int32_t mlx_array_ndim(const mlx_array* a) { return static_cast<int32_t>(mlx_cref(a).ndim()); }
int32_t mlx_array_dtype(const mlx_array* a) { return static_cast<int32_t>(mlx_cref(a).dtype().val()); }
size_t mlx_array_size(const mlx_array* a) { return mlx_cref(a).size(); }
size_t mlx_array_itemsize(const mlx_array* a) { return mlx_cref(a).itemsize(); }
size_t mlx_array_nbytes(const mlx_array* a) { return mlx_cref(a).nbytes(); }
int32_t mlx_array_dim(const mlx_array* a, int32_t dim, mlx_error* err) {
  int32_t out = 0;
  mlx_try(err, [&] { out = mlx_cref(a).shape(dim); });
  return out;
}
int64_t mlx_array_stride(const mlx_array* a, int32_t dim, mlx_error* err) {
  int64_t out = 0;
  mlx_try(err, [&] { out = mlx_cref(a).strides(dim); });
  return out;
}
int32_t mlx_array_device_type(const mlx_array* a) {
  return static_cast<int32_t>(mlx::core::default_device().type);
}
int32_t mlx_array_device_index(const mlx_array* a) { return mlx::core::default_device().index; }
uint64_t mlx_array_id(const mlx_array* a) { return static_cast<uint64_t>(mlx_cref(a).id()); }

size_t mlx_array_copy_shape(const mlx_array* a, int32_t* dims, size_t capacity) {
  const auto& shape = mlx_cref(a).shape();
  size_t n = shape.size() < capacity ? shape.size() : capacity;
  for (size_t i = 0; i < n; ++i) dims[i] = shape[i];
  return shape.size();
}

int32_t mlx_array_copy_int32(const mlx_array* a, int32_t* dst, int32_t capacity, mlx_error* err) {
  int32_t out = 0;
  mlx_try(err, [&] {
    auto arr = array(mlx_cref(a));
    arr.eval();
    if (arr.size() > static_cast<size_t>(capacity)) throw std::runtime_error("int32 buffer too small");
    for (size_t i = 0; i < arr.size(); ++i) dst[i] = arr.data<int32_t>()[i];
    out = static_cast<int32_t>(arr.size());
  });
  return out;
}

int32_t mlx_array_eval(mlx_array* a, mlx_error* err) {
  return mlx_try(err, [&] { mlx_ref(a).eval(); });
}

int32_t mlx_array_copy_bytes(const mlx_array* a, void* dst, size_t bytes, mlx_error* err) {
  return mlx_try(err, [&] {
    array arr = mlx_cref(a);
    arr.eval();
    if (arr.nbytes() > bytes) throw std::runtime_error("destination buffer too small");
    std::memcpy(dst, arr.data<void>(), arr.nbytes());
  });
}

double mlx_array_item_double(const mlx_array* a, mlx_error* err) {
  double out = 0;
  mlx_try(err, [&] {
    array arr = mlx_cref(a);
    arr.eval();
    switch (static_cast<mlx_dtype_code>(arr.dtype().val())) {
      case MLX_DTYPE_BOOL: out = arr.item<bool>(); break;
      case MLX_DTYPE_UINT8: out = arr.item<uint8_t>(); break;
      case MLX_DTYPE_UINT16: out = arr.item<uint16_t>(); break;
      case MLX_DTYPE_UINT32: out = arr.item<uint32_t>(); break;
      case MLX_DTYPE_UINT64: out = arr.item<uint64_t>(); break;
      case MLX_DTYPE_INT8: out = arr.item<int8_t>(); break;
      case MLX_DTYPE_INT16: out = arr.item<int16_t>(); break;
      case MLX_DTYPE_INT32: out = arr.item<int32_t>(); break;
      case MLX_DTYPE_INT64: out = arr.item<int64_t>(); break;
      case MLX_DTYPE_FLOAT16: out = arr.item<float16_t>(); break;
      case MLX_DTYPE_FLOAT64: out = arr.item<double>(); break;
      case MLX_DTYPE_BFLOAT16: out = arr.item<bfloat16_t>(); break;
      case MLX_DTYPE_COMPLEX64: out = arr.item<complex64_t>().real(); break;
      case MLX_DTYPE_FLOAT32:
      default: out = arr.item<float>(); break;
    }
  });
  return out;
}

// ---- array creation ----

#define MLX_TWO_ARRAY_OP(name, call)                                                                  \
  mlx_array* name(const mlx_array* a, const mlx_array* b,                                             \
                  int32_t dev, int32_t idx, mlx_error* err) {                                          \
    mlx_array* out = nullptr;                                                                         \
    int32_t rc = mlx_try(err, [&] { out = mlx_wrap(call(mlx_cref(a), mlx_cref(b), mlx_to_stream(dev, idx))); }); \
    return rc == 0 ? out : nullptr;                                                                   \
  }

#define MLX_ONE_ARRAY_OP(name, call)                                                                  \
  mlx_array* name(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err) {                      \
    mlx_array* out = nullptr;                                                                         \
    int32_t rc = mlx_try(err, [&] { out = mlx_wrap(call(mlx_cref(a), mlx_to_stream(dev, idx))); });     \
    return rc == 0 ? out : nullptr;                                                                   \
  }

mlx_array* mlx_op_arange(double start, double stop, double step, int32_t dtype,
                         int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    Stream s = mlx_to_stream(dev, idx);
    out = mlx_wrap(astype(arange(start, stop, step, s), mlx_to_dtype(dtype), s));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_linspace(double start, double stop, int32_t num,
                           int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(linspace(start, stop, num, true, float32, mlx_to_stream(dev, idx))); });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_full(const int32_t* dims, int32_t ndim, double value, int32_t dtype,
                       int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    Stream s = mlx_to_stream(dev, idx);
    out = mlx_wrap(full(mlx_to_shape(dims, ndim), array(value, mlx_to_dtype(dtype)),
                        mlx_to_dtype(dtype), s));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_zeros(const int32_t* dims, int32_t ndim, int32_t dtype,
                        int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(zeros(mlx_to_shape(dims, ndim), mlx_to_dtype(dtype), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_ones(const int32_t* dims, int32_t ndim, int32_t dtype,
                       int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(ones(mlx_to_shape(dims, ndim), mlx_to_dtype(dtype), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_eye(int32_t n, int32_t m, int32_t k, int32_t dtype,
                      int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(eye(n, m, k, mlx_to_dtype(dtype), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_astype(const mlx_array* a, int32_t dtype, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(astype(mlx_cref(a), mlx_to_dtype(dtype), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

MLX_ONE_ARRAY_OP(mlx_op_copy, copy)
MLX_ONE_ARRAY_OP(mlx_op_zeros_like, zeros_like)
MLX_ONE_ARRAY_OP(mlx_op_ones_like, ones_like)
MLX_ONE_ARRAY_OP(mlx_op_negative, negative)
MLX_ONE_ARRAY_OP(mlx_op_abs, abs)
MLX_ONE_ARRAY_OP(mlx_op_sign, sign)
MLX_ONE_ARRAY_OP(mlx_op_logical_not, logical_not)
MLX_ONE_ARRAY_OP(mlx_op_reciprocal, reciprocal)
MLX_ONE_ARRAY_OP(mlx_op_floor, floor)
MLX_ONE_ARRAY_OP(mlx_op_ceil, ceil)
MLX_ONE_ARRAY_OP(mlx_op_trunc, trunc)
MLX_ONE_ARRAY_OP(mlx_op_square, square)
MLX_ONE_ARRAY_OP(mlx_op_exp, exp)
MLX_ONE_ARRAY_OP(mlx_op_log, log)
MLX_ONE_ARRAY_OP(mlx_op_log2, log2)
MLX_ONE_ARRAY_OP(mlx_op_log10, log10)
MLX_ONE_ARRAY_OP(mlx_op_log1p, log1p)
MLX_ONE_ARRAY_OP(mlx_op_sigmoid, sigmoid)
MLX_ONE_ARRAY_OP(mlx_op_sin, sin)
MLX_ONE_ARRAY_OP(mlx_op_cos, cos)
MLX_ONE_ARRAY_OP(mlx_op_tan, tan)
MLX_ONE_ARRAY_OP(mlx_op_sinh, sinh)
MLX_ONE_ARRAY_OP(mlx_op_cosh, cosh)
MLX_ONE_ARRAY_OP(mlx_op_tanh, tanh)
MLX_ONE_ARRAY_OP(mlx_op_sqrt, sqrt)
MLX_ONE_ARRAY_OP(mlx_op_rsqrt, rsqrt)
MLX_ONE_ARRAY_OP(mlx_op_stop_gradient, stop_gradient)
MLX_ONE_ARRAY_OP(mlx_op_conjugate, conjugate)
MLX_ONE_ARRAY_OP(mlx_op_real, real)
MLX_ONE_ARRAY_OP(mlx_op_imag, imag)
MLX_ONE_ARRAY_OP(mlx_op_bitwise_invert, bitwise_invert)

MLX_TWO_ARRAY_OP(mlx_op_add, add)
MLX_TWO_ARRAY_OP(mlx_op_subtract, subtract)
MLX_TWO_ARRAY_OP(mlx_op_multiply, multiply)
MLX_TWO_ARRAY_OP(mlx_op_divide, divide)
MLX_TWO_ARRAY_OP(mlx_op_remainder, remainder)
MLX_TWO_ARRAY_OP(mlx_op_maximum, maximum)
MLX_TWO_ARRAY_OP(mlx_op_minimum, minimum)
MLX_TWO_ARRAY_OP(mlx_op_power, power)
MLX_TWO_ARRAY_OP(mlx_op_equal, equal)
MLX_TWO_ARRAY_OP(mlx_op_not_equal, not_equal)
MLX_TWO_ARRAY_OP(mlx_op_greater, greater)
MLX_TWO_ARRAY_OP(mlx_op_less, less)
MLX_TWO_ARRAY_OP(mlx_op_greater_equal, greater_equal)
MLX_TWO_ARRAY_OP(mlx_op_less_equal, less_equal)
MLX_TWO_ARRAY_OP(mlx_op_logical_and, logical_and)
MLX_TWO_ARRAY_OP(mlx_op_logical_or, logical_or)
MLX_TWO_ARRAY_OP(mlx_op_matmul, matmul)
MLX_TWO_ARRAY_OP(mlx_op_arctan2, arctan2)
MLX_TWO_ARRAY_OP(mlx_op_logaddexp, logaddexp)
MLX_TWO_ARRAY_OP(mlx_op_bitwise_and, bitwise_and)
MLX_TWO_ARRAY_OP(mlx_op_bitwise_or, bitwise_or)
MLX_TWO_ARRAY_OP(mlx_op_bitwise_xor, bitwise_xor)
MLX_TWO_ARRAY_OP(mlx_op_left_shift, left_shift)
MLX_TWO_ARRAY_OP(mlx_op_right_shift, right_shift)

mlx_array* mlx_op_multiply_scalar(const mlx_array* a, double value,
                                  int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  mlx_try(err, [&] { out = mlx_wrap(multiply(mlx_cref(a), array(value), mlx_to_stream(dev, idx))); });
  return out;
}

mlx_array* mlx_op_add_scalar(const mlx_array* a, double value,
                            int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  mlx_try(err, [&] { out = mlx_wrap(add(mlx_cref(a), array(value), mlx_to_stream(dev, idx))); });
  return out;
}

mlx_array* mlx_op_reshape(const mlx_array* a, const int32_t* dims, int32_t ndim,
                          int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(reshape(mlx_cref(a), mlx_to_shape(dims, ndim), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_transpose_axes(const mlx_array* a, const int32_t* axes, int32_t n, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::vector<int> v(axes, axes + n);
    out = mlx_wrap(transpose(mlx_cref(a), v, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_transpose(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(transpose(mlx_cref(a), mlx_to_stream(dev, idx))); });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_flatten(const mlx_array* a, int32_t start, int32_t end,
                          int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(flatten(mlx_cref(a), start, end, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_squeeze_axis(const mlx_array* a, int32_t axis, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(squeeze(mlx_cref(a), axis, mlx_to_stream(dev, idx))); });
  return rc == 0 ? out : nullptr;
}
MLX_ONE_ARRAY_OP(mlx_op_squeeze, squeeze)

mlx_array* mlx_op_expand_dims(const mlx_array* a, int32_t axis, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(expand_dims(mlx_cref(a), axis, mlx_to_stream(dev, idx))); });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_slice(const mlx_array* a, const int32_t* starts, const int32_t* ends,
                        const int32_t* strides, int32_t ndim,
                        int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::vector<int> st(starts, starts + ndim), en(ends, ends + ndim), sp(strides, strides + ndim);
    Shape ss, ee, sp2;
    for (int v : st) ss.push_back(v);
    for (int v : en) ee.push_back(v);
    for (int v : sp) sp2.push_back(v);
    out = mlx_wrap(slice(mlx_cref(a), ss, ee, sp2, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_take(const mlx_array* a, const mlx_array* indices, int32_t axis,
                       int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(take(mlx_cref(a), mlx_cref(indices), axis, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_concatenate_3(const mlx_array* a, const mlx_array* b, const mlx_array* c,
                                int32_t axis, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::vector<array> inputs;
    inputs.push_back(mlx_cref(a));
    inputs.push_back(mlx_cref(b));
    if (c != nullptr) inputs.push_back(mlx_cref(c));
    out = mlx_wrap(concatenate(inputs, axis, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_concatenate(mlx_array** arrays, int32_t count, int32_t axis,
                              int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(concatenate(mlx_unwrap(arrays, count), axis, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_stack(mlx_array** arrays, int32_t count, int32_t axis,
                        int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(stack(mlx_unwrap(arrays, count), axis, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_where(const mlx_array* cond, const mlx_array* a, const mlx_array* b,
                        int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(where(mlx_cref(cond), mlx_cref(a), mlx_cref(b), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_softmax_axis(const mlx_array* a, int32_t axis, int32_t precise,
                               int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(softmax(mlx_cref(a), std::vector<int>{axis}, precise != 0,
                           mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_softmax(const mlx_array* a, int32_t precise,
                          int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(softmax(mlx_cref(a), precise != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_sum_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                           int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(sum(mlx_cref(a), axis, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_sum(const mlx_array* a, int32_t keepdims, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(sum(mlx_cref(a), keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_mean_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                            int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(mean(mlx_cref(a), axis, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_max_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                           int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(max(mlx_cref(a), axis, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_min_axis(const mlx_array* a, int32_t axis, int32_t keepdims,
                           int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(min(mlx_cref(a), axis, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_argmax(const mlx_array* a, int32_t axis, int32_t keepdims,
                         int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(argmax(mlx_cref(a), axis, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_argmin(const mlx_array* a, int32_t axis, int32_t keepdims,
                         int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(argmin(mlx_cref(a), axis, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_op_topk(const mlx_array* a, int32_t k, int32_t axis,
                       int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(topk(mlx_cref(a), k, axis, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

// ---- fast fused operations ----

mlx_array* mlx_fast_rms_norm(const mlx_array* x, const mlx_array* weight, float eps,
                             int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::optional<array> w = weight == nullptr ? std::nullopt : std::optional<array>(mlx_cref(weight));
    out = mlx_wrap(fast::rms_norm(mlx_cref(x), w, eps, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_fast_layer_norm(const mlx_array* x, const mlx_array* weight,
                               const mlx_array* bias, float eps,
                               int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::optional<array> w = weight == nullptr ? std::nullopt : std::optional<array>(mlx_cref(weight));
    std::optional<array> b = bias == nullptr ? std::nullopt : std::optional<array>(mlx_cref(bias));
    out = mlx_wrap(fast::layer_norm(mlx_cref(x), w, b, eps, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_fast_rope(const mlx_array* x, int32_t dims, int32_t traditional,
                         float base, float scale, int32_t offset,
                         int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(fast::rope(mlx_cref(x), dims, traditional != 0, std::optional<float>(base),
                              scale, offset, std::nullopt, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_fast_sdpa(const mlx_array* q, const mlx_array* k, const mlx_array* v,
                         float scale, int32_t window_size, const char* mask_mode,
                         const mlx_array* mask, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::optional<array> m = mask == nullptr ? std::nullopt : std::optional<array>(mlx_cref(mask));
    out = mlx_wrap(fast::scaled_dot_product_attention(
        mlx_cref(q), mlx_cref(k), mlx_cref(v), scale, window_size, mlx_to_string(mask_mode),
        m, std::nullopt, false, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_einsum(const char* subscripts, mlx_array** arrays, int32_t count,
                      int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(einsum(mlx_to_string(subscripts), mlx_unwrap(arrays, count),
                          mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

// ---- random ----

mlx_array* mlx_random_key(uint64_t seed, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(random::key(seed)); });
  return rc == 0 ? out : nullptr;
}

void mlx_random_seed(uint64_t seed) { random::seed(seed); }

mlx_array* mlx_random_uniform(const mlx_array* key, const int32_t* dims, int32_t ndim,
                              int32_t dtype, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(random::uniform(mlx_to_shape(dims, ndim), mlx_to_dtype(dtype),
                                   mlx_cref(key), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_random_normal(const mlx_array* key, const int32_t* dims, int32_t ndim,
                             int32_t dtype, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(random::normal(mlx_to_shape(dims, ndim), mlx_to_dtype(dtype),
                                  std::nullopt, std::nullopt, mlx_cref(key), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_random_randint(const mlx_array* key, int32_t low, int32_t high,
                              const int32_t* dims, int32_t ndim, int32_t dtype,
                              int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(random::randint(low, high, mlx_to_shape(dims, ndim), mlx_to_dtype(dtype),
                                   mlx_cref(key), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_random_categorical(const mlx_array* key, const mlx_array* a, int32_t axis,
                                  int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(random::categorical(mlx_cref(a), axis, mlx_cref(key), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

// ---- FFT / linalg / transforms ----

mlx_array* mlx_fft_fftn(const mlx_array* a, const int32_t* axes, int32_t naxes,
                        int32_t norm, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(fft::fftn(mlx_cref(a), mlx_to_ints(axes, naxes),
                        static_cast<fft::FFTNorm>(norm), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_fft_ifftn(const mlx_array* a, const int32_t* axes, int32_t naxes,
                         int32_t norm, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(fft::ifftn(mlx_cref(a), mlx_to_ints(axes, naxes),
                         static_cast<fft::FFTNorm>(norm), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_fft_fftfreq(int32_t n, double d, int32_t dtype,
                           int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(fft::fftfreq(n, d, mlx_to_dtype(dtype), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}
MLX_ONE_ARRAY_OP(mlx_fft_fftshift, fft::fftshift)
MLX_ONE_ARRAY_OP(mlx_fft_ifftshift, fft::ifftshift)

mlx_array* mlx_linalg_norm(const mlx_array* a, const int32_t* axes, int32_t naxes,
                           int32_t keepdims, double ord, int32_t dev, int32_t idx,
                           mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    std::optional<std::vector<int>> ax = naxes > 0
        ? std::optional<std::vector<int>>(mlx_to_ints(axes, naxes)) : std::nullopt;
    out = mlx_wrap(linalg::norm(mlx_cref(a), ord, ax, keepdims != 0, mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_linalg_inv(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(linalg::inv(mlx_cref(a), mlx_to_stream(dev, idx))); });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_linalg_det(const mlx_array* a, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = mlx_wrap(linalg::det(mlx_cref(a), mlx_to_stream(dev, idx))); });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_linalg_solve(const mlx_array* a, const mlx_array* b,
                            int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(linalg::solve(mlx_cref(a), mlx_cref(b), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

int32_t mlx_transforms_eval(mlx_array** arrays, int32_t count, mlx_error* err) {
  return mlx_try(err, [&] { eval(mlx_unwrap(arrays, count)); });
}

int32_t mlx_transforms_async_eval(mlx_array** arrays, int32_t count, mlx_error* err) {
  return mlx_try(err, [&] { async_eval(mlx_unwrap(arrays, count)); });
}

void mlx_compile_disable() { disable_compile(); }
void mlx_compile_enable() { enable_compile(); }
void mlx_compile_set_mode(int32_t mode) { set_compile_mode(static_cast<CompileMode>(mode)); }

// ---- memory ----

size_t mlx_memory_active() { return get_active_memory(); }
size_t mlx_memory_peak() { return get_peak_memory(); }
size_t mlx_memory_cache() { return get_cache_memory(); }
size_t mlx_memory_limit(size_t limit) { return set_memory_limit(limit); }
size_t mlx_memory_get_limit() { return get_memory_limit(); }
size_t mlx_memory_cache_limit(size_t limit) { return set_cache_limit(limit); }
void mlx_memory_clear_cache() { clear_cache(); }
void mlx_memory_reset_peak() { reset_peak_memory(); }

// ---- IO ----

int32_t mlx_io_save(const char* file, const mlx_array* a, mlx_error* err) {
  return mlx_try(err, [&] { save(mlx_to_string(file), mlx_cref(a)); });
}

mlx_array* mlx_io_load(const char* file, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    out = mlx_wrap(load(mlx_to_string(file), mlx_to_stream(dev, idx)));
  });
  return rc == 0 ? out : nullptr;
}

int32_t mlx_io_num_tensors(const char* file, mlx_error* err) {
  int32_t out = 0;
  mlx_try(err, [&] { out = static_cast<int32_t>(load_safetensors(mlx_to_string(file)).first.size()); });
  return out;
}

int32_t mlx_io_tensor_names(const char* file, char* names, size_t names_bytes, mlx_error* err) {
  return mlx_try(err, [&] {
    auto tensors = load_safetensors(mlx_to_string(file)).first;
    std::string all;
    for (const auto& kv : tensors) {
      all += kv.first;
      all.push_back('\n');
    }
    if (all.size() >= names_bytes) throw std::runtime_error("names buffer too small");
    std::memcpy(names, all.data(), all.size());
    names[all.size()] = '\0';
  });
}

mlx_array* mlx_io_load_safetensors(const char* file, const char* name,
                                   int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    auto tensors = load_safetensors(mlx_to_string(file), mlx_to_stream(dev, idx)).first;
    auto it = tensors.find(mlx_to_string(name));
    if (it == tensors.end()) throw std::runtime_error("tensor not found: " + mlx_to_string(name));
    // Keep the backing storage alive for the process lifetime. The Java array
    // handle owns a shallow copy of the MLX array, so both share the buffer.
    static std::vector<array> registry;
    registry.push_back(it->second);
    out = mlx_wrap(array(registry.back()));
  });
  return rc == 0 ? out : nullptr;
}

mlx_handle* mlx_io_load_safetensors_bundle(const char* file, int32_t dev, int32_t idx, mlx_error* err) {
  mlx_handle* out = nullptr;
  mlx_try(err, [&] {
    auto tensors = load_safetensors(mlx_to_string(file), mlx_to_stream(dev, idx)).first;
    out = new mlx_handle();
    out->bundle = std::move(tensors);
  });
  return out;
}

int32_t mlx_io_bundle_has(const mlx_handle* bundle, const char* name) {
  if (bundle == nullptr || name == nullptr) return 0;
  return bundle->bundle.find(mlx_to_string(name)) != bundle->bundle.end() ? 1 : 0;
}

mlx_array* mlx_io_bundle_get(const mlx_handle* bundle, const char* name,
                             int32_t dev, int32_t idx, mlx_error* err) {
  mlx_array* out = nullptr;
  mlx_try(err, [&] {
    if (bundle == nullptr) throw std::invalid_argument("null bundle");
    auto it = bundle->bundle.find(mlx_to_string(name));
    if (it == bundle->bundle.end()) throw std::runtime_error("tensor not found: " + std::string(name));
    out = mlx_wrap(array(it->second));
  });
  return out;
}

size_t mlx_io_bundle_size(const mlx_handle* bundle) {
  return bundle == nullptr ? 0 : bundle->bundle.size();
}

// ---- handles ----

mlx_handle* mlx_handle_from_array(const mlx_array* a, mlx_error* err) {
  mlx_handle* out = nullptr;
  int32_t rc = mlx_try(err, [&] { out = new mlx_handle(array(mlx_cref(a))); });
  return rc == 0 ? out : nullptr;
}

mlx_array* mlx_handle_array(const mlx_handle* h, mlx_error* err) {
  mlx_array* out = nullptr;
  int32_t rc = mlx_try(err, [&] {
    if (h == nullptr) throw std::invalid_argument("null mlx_handle");
    out = mlx_wrap(array(h->value.value()));
  });
  return rc == 0 ? out : nullptr;
}

} // extern "C"

