package org.bytedeco.mlx;

import org.bytedeco.javacpp.*;
import static org.bytedeco.mlx.global.mlx.*;
import org.bytedeco.mlx.mlx_array;

import java.util.Arrays;

/** Java facade for MLX C ABI: dtype/device constants, ops and lifecycle helpers. */
public final class MLX {
    public static final int DTYPE_BOOL = MLX_DTYPE_BOOL;
    public static final int DTYPE_UINT8 = MLX_DTYPE_UINT8;
    public static final int DTYPE_UINT16 = MLX_DTYPE_UINT16;
    public static final int DTYPE_UINT32 = MLX_DTYPE_UINT32;
    public static final int DTYPE_UINT64 = MLX_DTYPE_UINT64;
    public static final int DTYPE_INT8 = MLX_DTYPE_INT8;
    public static final int DTYPE_INT16 = MLX_DTYPE_INT16;
    public static final int DTYPE_INT32 = MLX_DTYPE_INT32;
    public static final int DTYPE_INT64 = MLX_DTYPE_INT64;
    public static final int DTYPE_FLOAT16 = MLX_DTYPE_FLOAT16;
    public static final int DTYPE_FLOAT32 = MLX_DTYPE_FLOAT32;
    public static final int DTYPE_FLOAT64 = MLX_DTYPE_FLOAT64;
    public static final int DTYPE_BFLOAT16 = MLX_DTYPE_BFLOAT16;
    public static final int DTYPE_COMPLEX64 = MLX_DTYPE_COMPLEX64;

    public static final int DEVICE_CPU = MLX_DEVICE_CPU;
    public static final int DEVICE_GPU = MLX_DEVICE_GPU;

    public static final int COMPILE_DISABLED = MLX_COMPILE_DISABLED;
    public static final int COMPILE_NO_SIMPLIFY = MLX_COMPILE_NO_SIMPLIFY;
    public static final int COMPILE_NO_FUSE = MLX_COMPILE_NO_FUSE;
    public static final int COMPILE_ENABLED = MLX_COMPILE_ENABLED;

    public static final int FFT_BACKWARD = MLX_FFT_BACKWARD;
    public static final int FFT_ORTHO = MLX_FFT_ORTHO;
    public static final int FFT_FORWARD = MLX_FFT_FORWARD;

    private static final ThreadLocal<mlx_error> LAST_ERROR =
            ThreadLocal.withInitial(mlx_error::new);

    private MLX() {}

    public static String version() { return mlx_version_string().getString(); }

    static String mlxLastError() {
        return LAST_ERROR.get().message().getString();
    }

    private static void check(int rc) {
        if (rc != 0) throw new IllegalStateException(mlxLastError());
    }

    public static mlx_error error() { return LAST_ERROR.get(); }

    public static String lastError() { return LAST_ERROR.get().message().getString(); }

    private static MlxArray wrap(Pointer p) {
        if (p == null || p.isNull()) {
            String message = mlxLastError();
            throw new IllegalStateException(message.isEmpty() ? "native call returned null" : message);
        }
        return new MlxArray(p);
    }

    public static MlxArray scalar(double value, int dtype) {
        return wrap(mlx_array_from_scalar_double(value, dtype, LAST_ERROR.get()));
    }

    public static MlxArray fromFloatArray(float[] data, int[] shape) {
        if (data.length == 0) throw new IllegalArgumentException("empty data");
        FloatPointer p = new FloatPointer(data);
        return wrap(mlx_array_copy_data(p, new IntPointer(shape), shape.length, DTYPE_FLOAT32, LAST_ERROR.get()));
    }

    public static MlxArray fromDoubleArray(double[] data, int[] shape) {
        if (data.length == 0) throw new IllegalArgumentException("empty data");
        DoublePointer p = new DoublePointer(data);
        return wrap(mlx_array_copy_data(p, new IntPointer(shape), shape.length, DTYPE_FLOAT64, LAST_ERROR.get()));
    }

    public static MlxArray arange(double start, double stop, double step, int dtype, int device, int index) {
        return wrap(mlx_op_arange(start, stop, step, dtype, device, index, LAST_ERROR.get()));
    }

    public static MlxArray linspace(double start, double stop, int num, int device, int index) {
        return wrap(mlx_op_linspace(start, stop, num, device, index, LAST_ERROR.get()));
    }

    public static MlxArray full(int[] shape, double value, int dtype, int device, int index) {
        return wrap(mlx_op_full(new IntPointer(shape), shape.length, value, dtype, device, index, LAST_ERROR.get()));
    }

    public static MlxArray zeros(int[] shape, int dtype, int device, int index) {
        return wrap(mlx_op_zeros(new IntPointer(shape), shape.length, dtype, device, index, LAST_ERROR.get()));
    }

    public static MlxArray ones(int[] shape, int dtype, int device, int index) {
        return wrap(mlx_op_ones(new IntPointer(shape), shape.length, dtype, device, index, LAST_ERROR.get()));
    }

    public static MlxArray eye(int n, int m, int k, int dtype, int device, int index) {
        return wrap(mlx_op_eye(n, m, k, dtype, device, index, LAST_ERROR.get()));
    }

    public static MlxArray astype(MlxArray a, int dtype, int device, int index) {
        return wrap(mlx_op_astype(a, dtype, device, index, LAST_ERROR.get()));
    }

    public static MlxArray copy(MlxArray a, int device, int index) {
        return wrap(mlx_op_copy(a, device, index, LAST_ERROR.get()));
    }

    public static MlxArray add(MlxArray a, MlxArray b, int device, int index) {
        return wrap(mlx_op_add(a, b, device, index, LAST_ERROR.get()));
    }
    public static MlxArray subtract(MlxArray a, MlxArray b, int device, int index) {
        return wrap(mlx_op_subtract(a, b, device, index, LAST_ERROR.get()));
    }
    public static MlxArray multiply(MlxArray a, MlxArray b, int device, int index) {
        return wrap(mlx_op_multiply(a, b, device, index, LAST_ERROR.get()));
    }
    public static MlxArray divide(MlxArray a, MlxArray b, int device, int index) {
        return wrap(mlx_op_divide(a, b, device, index, LAST_ERROR.get()));
    }
    public static MlxArray multiply(MlxArray a, double value, int device, int index) {
        return wrap(mlx_op_multiply_scalar(a, value, device, index, LAST_ERROR.get()));
    }
    public static MlxArray add(MlxArray a, double value, int device, int index) {
        return wrap(mlx_op_add_scalar(a, value, device, index, LAST_ERROR.get()));
    }
    public static MlxArray matmul(MlxArray a, MlxArray b, int device, int index) {
        return wrap(mlx_op_matmul(a, b, device, index, LAST_ERROR.get()));
    }
    public static MlxArray fromIntArray(int[] data) {
        return wrap(mlx_array_copy_data(new IntPointer(data), new IntPointer(new int[]{data.length}),
                1, DTYPE_INT32, LAST_ERROR.get()));
    }
    public static MlxArray slice(MlxArray a, int[] starts, int[] ends, int[] strides,
                                 int device, int index) {
        int[] realStrides = strides == null ? new int[starts.length] : strides;
        java.util.Arrays.fill(realStrides, 1);
        int[] realEnds = ends.clone();
        for (int i = 0; i < realEnds.length; i++) if (realEnds[i] < 0) realEnds[i] = a.dim(i) + realEnds[i];
        return wrap(mlx_op_slice(a, new IntPointer(starts), new IntPointer(realEnds),
                new IntPointer(realStrides), starts.length, device, index, LAST_ERROR.get()));
    }

    public static MlxArray sigmoid(MlxArray a, int device, int index) {
        return wrap(mlx_op_sigmoid(a, device, index, LAST_ERROR.get()));
    }
    public static MlxArray cos(MlxArray a, int device, int index) {
        return wrap(mlx_op_cos(a, device, index, LAST_ERROR.get()));
    }
    public static MlxArray sin(MlxArray a, int device, int index) {
        return wrap(mlx_op_sin(a, device, index, LAST_ERROR.get()));
    }
    public static MlxArray reshape(MlxArray a, int[] shape, int device, int index) {
        return wrap(mlx_op_reshape(a, new IntPointer(shape), shape.length, device, index, LAST_ERROR.get()));
    }
    public static MlxArray transpose(MlxArray a, int[] axes, int device, int index) {
        return wrap(mlx_op_transpose_axes(a, axes == null ? null : new IntPointer(axes), axes == null ? 0 : axes.length, device, index, LAST_ERROR.get()));
    }

    public static MlxArray transpose(MlxArray a, int device, int index) {
        return wrap(mlx_op_transpose(a, device, index, LAST_ERROR.get()));
    }
    public static MlxArray softmax(MlxArray a, int axis, boolean precise, int device, int index) {
        return wrap(mlx_op_softmax_axis(a, axis, precise ? 1 : 0, device, index, LAST_ERROR.get()));
    }
    public static MlxArray sum(MlxArray a, int axis, boolean keepDims, int device, int index) {
        return wrap(mlx_op_sum_axis(a, axis, keepDims ? 1 : 0, device, index, LAST_ERROR.get()));
    }
    public static MlxArray mean(MlxArray a, int axis, boolean keepDims, int device, int index) {
        return wrap(mlx_op_mean_axis(a, axis, keepDims ? 1 : 0, device, index, LAST_ERROR.get()));
    }
    public static MlxArray argmax(MlxArray a, int axis, boolean keepDims, int device, int index) {
        return wrap(mlx_op_argmax(a, axis, keepDims ? 1 : 0, device, index, LAST_ERROR.get()));
    }
    public static MlxArray take(MlxArray a, MlxArray indices, int axis, int device, int index) {
        return wrap(mlx_op_take(a, indices, axis, device, index, LAST_ERROR.get()));
    }
    public static MlxArray concatenate(MlxArray[] arrays, int axis, int device, int index) {
        PointerPointer<MlxArray> pp = new PointerPointer<>(arrays);
        return wrap(mlx_op_concatenate(pp, arrays.length, axis, device, index, LAST_ERROR.get()));
    }
    public static MlxArray concatenate3(MlxArray a, MlxArray b, MlxArray c, int axis,
                                         int device, int index) {
        return wrap(mlx_op_concatenate_3(a, b, c, axis, device, index, LAST_ERROR.get()));
    }
    public static MlxArray stack(MlxArray[] arrays, int axis, int device, int index) {
        PointerPointer<MlxArray> pp = new PointerPointer<>(arrays);
        return wrap(mlx_op_stack(pp, arrays.length, axis, device, index, LAST_ERROR.get()));
    }
    public static MlxArray sdpa(MlxArray q, MlxArray k, MlxArray v, float scale,
                                int windowSize, String maskMode, MlxArray mask,
                                int device, int index) {
        return wrap(mlx_fast_sdpa(q, k, v, scale, windowSize,
                new BytePointer(maskMode == null ? "" : maskMode),
                mask, device, index, LAST_ERROR.get()));
    }
    public static MlxArray rmsNorm(MlxArray x, MlxArray weight, float eps, int device, int index) {
        return wrap(mlx_fast_rms_norm(x, weight, eps, device, index, LAST_ERROR.get()));
    }
    public static MlxArray rope(MlxArray x, int dims, boolean traditional, float base,
                                float scale, int offset, int device, int index) {
        return wrap(mlx_fast_rope(x, dims, traditional ? 1 : 0, base, scale, offset,
                                  device, index, LAST_ERROR.get()));
    }
    public static MlxArray randomKey(long seed) {
        return wrap(mlx_random_key(seed, LAST_ERROR.get()));
    }
    public static void randomSeed(long seed) { mlx_random_seed(seed); }
    public static MlxArray randomUniform(MlxArray key, int[] shape, int dtype, int device, int index) {
        return wrap(mlx_random_uniform(key, new IntPointer(shape), shape.length, dtype,
                                       device, index, LAST_ERROR.get()));
    }
    public static MlxArray randomNormal(MlxArray key, int[] shape, int dtype, int device, int index) {
        return wrap(mlx_random_normal(key, new IntPointer(shape), shape.length, dtype,
                                      device, index, LAST_ERROR.get()));
    }
    public static MlxArray load(String path, int device, int index) {
        return wrap(mlx_io_load(new BytePointer(path), device, index, LAST_ERROR.get()));
    }
    public static MlxHandle loadSafetensorsBundle(String path, int device, int index) {
        return new MlxHandle(wrapHandle(mlx_io_load_safetensors_bundle(
                new BytePointer(path), device, index, LAST_ERROR.get())));
    }

    private static Pointer wrapHandle(Pointer p) {
        if (p == null || p.isNull()) throw new IllegalStateException(mlxLastError());
        return p;
    }

    public static MlxArray loadSafetensors(String path, String name, int device, int index) {
        return wrap(mlx_io_load_safetensors(new BytePointer(path), new BytePointer(name),
                                            device, index, LAST_ERROR.get()));
    }
    public static int numTensors(String path) {
        int rc = mlx_io_num_tensors(new BytePointer(path), LAST_ERROR.get());
        check(rc < 0 ? rc : 0);
        return rc;
    }
    public static String tensorNames(String path) {
        BytePointer buf = new BytePointer(1 << 20);
        check(mlx_io_tensor_names(new BytePointer(path), buf, buf.capacity(), LAST_ERROR.get()));
        return buf.getString();
    }
    public static void save(String path, MlxArray a) {
        check(mlx_io_save(new BytePointer(path), a, LAST_ERROR.get()));
    }
    public static void eval(MlxArray... arrays) {
        PointerPointer<MlxArray> pp = new PointerPointer<>(arrays);
        check(mlx_transforms_eval(pp, arrays.length, LAST_ERROR.get()));
    }
    public static void compileEnable() { mlx_compile_enable(); }
    public static void compileDisable() { mlx_compile_disable(); }
    public static void compileMode(int mode) { mlx_compile_set_mode(mode); }
    public static long setMemoryLimit(long limit) { return mlx_memory_limit(limit); }
    public static long setCacheLimit(long limit) { return mlx_memory_cache_limit(limit); }
    public static long activeMemory() { return mlx_memory_active(); }
    public static long peakMemory() { return mlx_memory_peak(); }
    public static long cacheMemory() { return mlx_memory_cache(); }
    public static void clearCache() { mlx_memory_clear_cache(); }
    public static void resetPeakMemory() { mlx_memory_reset_peak(); }
}
