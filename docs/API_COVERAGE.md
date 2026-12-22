# C ABI & Java API Coverage

`src/main/resources/org/bytedeco/mlx/include/mlx.h` is the single source of truth for the JavaCPP parser. It exports **95 C functions** over POD types plus 4 enums (`mlx_dtype_code`, `mlx_device_type`, `mlx_compile_mode`, `mlx_fft_norm`). All C++ exceptions are caught inside `src/main/cpp/mlx_shim.cpp` and converted to `mlx_error`; functions returning `mlx_array*` or `mlx_handle*` return `NULL` on error and populate the thread-local `MLX.error()` message.

## Categories

| Category | C ABI functions | Java entry points |
| --- | --- | --- |
| Lifecycle / introspection | `mlx_version_string`, `mlx_array_copy_data`, `mlx_array_from_data`, `mlx_array_from_scalar_double`, `mlx_array_free`, `mlx_handle_free`, `mlx_array_ndim`, `mlx_array_dtype`, `mlx_array_size`, `mlx_array_itemsize`, `mlx_array_nbytes`, `mlx_array_dim`, `mlx_array_stride`, `mlx_array_device_type`, `mlx_array_device_index`, `mlx_array_id`, `mlx_array_eval`, `mlx_array_copy_bytes`, `mlx_array_copy_shape`, `mlx_array_copy_int32` | `MLX.version`, `MLX.fromFloatArray`, `MLX.fromDoubleArray`, `MLX.fromIntArray`, `MLX.scalar`, `MlxArray.*` |
| Unary ops (34 macro declarations) | `mlx_op_copy`, `zeros_like`, `ones_like`, `negative`, `abs`, `sign`, `logical_not`, `reciprocal`, `floor`, `ceil`, `trunc`, `square`, `exp`, `log`, `log2`, `log10`, `log1p`, `sigmoid`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `sqrt`, `rsqrt`, `stop_gradient`, `conjugate`, `real`, `imag`, `bitwise_invert`, `squeeze`, `fft_fftshift`, `fft_ifftshift` | `MLX.sigmoid`, `MLX.cos`, `MLX.sin`, plus direct `org.bytedeco.mlx.global.mlx.*` |
| Binary ops (24 macro declarations) | `add`, `subtract`, `multiply`, `divide`, `remainder`, `maximum`, `minimum`, `power`, `equal`, `not_equal`, `greater`, `less`, `greater_equal`, `less_equal`, `logical_and`, `logical_or`, `matmul`, `arctan2`, plus scalar/creation/shape/FFT/reduction signatures | `MLX.add`, `MLX.subtract`, `MLX.multiply`, `MLX.divide`, `MLX.matmul`, etc. |
| Shape / indexing | `mlx_op_reshape`, `mlx_op_transpose`, `mlx_op_slice`, `mlx_op_take`, `mlx_op_concatenate_3`, `mlx_op_stack`, `mlx_op_where` | `MLX.reshape`, `MLX.transpose`, `MLX.slice`, `MLX.take`, `MLX.concatenate3`, `MLX.stack` |
| Reductions & softmax | `mlx_op_sum`, `mlx_op_mean`, `mlx_op_argmax`, `mlx_op_softmax` | `MLX.sum`, `MLX.mean`, `MLX.argmax`, `MLX.softmax` |
| Fast transforms | `mlx_fast_rms_norm`, `mlx_fast_rope`, `mlx_fast_sdpa` | `MLX.rmsNorm`, `MLX.rope`, `MLX.sdpa` |
| Random | `mlx_random_key`, `mlx_random_seed`, `mlx_random_uniform`, `mlx_random_normal`, `mlx_random_randint`, `mlx_random_categorical` | `MLX.randomKey`, `MLX.randomSeed`, `MLX.randomUniform`, `MLX.randomNormal` |
| FFT | `mlx_fft_fftn`, `mlx_fft_ifftn`, `mlx_fft_fftfreq` | `org.bytedeco.mlx.global.mlx.mlx_fft_*` |
| Linear algebra | `mlx_linalg_norm`, `mlx_linalg_inv`, `mlx_linalg_det`, `mlx_linalg_solve`, `mlx_einsum` | `org.bytedeco.mlx.global.mlx.mlx_linalg_*` |
| Compile / memory / eval | `mlx_transforms_eval`, `mlx_transforms_async_eval`, `mlx_compile_*`, `mlx_memory_*` | `MLX.eval`, `MLX.compileMode`, `MLX.activeMemory`, `MLX.peakMemory`, `MLX.cacheMemory`, `MLX.clearCache`, `MLX.setMemoryLimit`, `MLX.setCacheLimit` |
| Safetensors / I/O | `mlx_io_save`, `mlx_io_load`, `mlx_io_num_tensors`, `mlx_io_tensor_names`, `mlx_io_load_safetensors`, `mlx_io_load_safetensors_bundle`, `mlx_io_bundle_*`, `mlx_handle_from_array`, `mlx_handle_array` | `MLX.save`, `MLX.load`, `MLX.numTensors`, `MLX.tensorNames`, `MLX.loadSafetensors`, `MLX.loadSafetensorsBundle`, `MlxHandle` |

## Backend-specific constraints

- `mlx_fast_sdpa` requires rank-4 tensors `[batch, seq, heads, head_dim]`; query and keys must share `head_dim`, and keys/values must share the number of KV heads (GQA/MQA is supported).
- `mlx_fast_rope` expects at least rank-3 tensors `[batch, heads, seq, head_dim]` or `[batch, seq, heads, head_dim]` (MLX normalizes internally to `[B, N, T, D]`); `dims` must be even and `<= head_dim`.
- `mlx_linalg_inv`, `mlx_linalg_det`, and `mlx_linalg_solve` are CPU-only in the upstream MLX CUDA backend; pass `MLX.DEVICE_CPU` explicitly for those operations.
- `MLX.DTYPE_FLOAT64` is not supported on the CUDA device; use `FLOAT32` or `BFLOAT16` for GPU tensors.
- Tensor copies to Java arrays (`toFloatArray`, `toIntArray`) invoke CUDA JIT and require `CUDA_HOME` / `CUDA_PATH` to point to a CUDA toolkit installation.

## Coverage test

`examples/MlxApiStress.java` validates 286 assertions across CPU and GPU devices plus safetensors/Numpy round-trip I/O. See [STRESS.md](STRESS.md) for the exact command and measured output.
