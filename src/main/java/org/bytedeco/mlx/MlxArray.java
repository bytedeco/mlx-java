package org.bytedeco.mlx;

import org.bytedeco.javacpp.*;
import static org.bytedeco.mlx.global.mlx.*;

/** Java class counterpart of mlx::core::array. Owns the native C ABI handle. */
public class MlxArray extends mlx_array {
    static { Loader.load(); }

    public MlxArray() { super(); }
    public MlxArray(Pointer p) { super(p); }

    public int ndim() { return mlx_array_ndim(this); }
    public int dtype() { return mlx_array_dtype(this); }
    public long size() { return mlx_array_size(this); }
    public long itemsize() { return mlx_array_itemsize(this); }
    public long nbytes() { return mlx_array_nbytes(this); }
    public int dim(int dimension) { return mlx_array_dim(this, dimension, MLX.error()); }
    public long stride(int dimension) { return mlx_array_stride(this, dimension, MLX.error()); }
    public int deviceType() { return mlx_array_device_type(this); }
    public int deviceIndex() { return mlx_array_device_index(this); }
    public long id() { return mlx_array_id(this); }
    public int eval() { return mlx_array_eval(this, MLX.error()); }

    public int[] shape() {
        int[] out = new int[Math.max(1, ndim())];
        long n = mlx_array_copy_shape(this, out, out.length);
        if (n > out.length) out = new int[(int) n];
        mlx_array_copy_shape(this, out, out.length);
        return out;
    }

    public int[] toIntArray() {
        eval();
        int n = (int) size();
        IntPointer p = new IntPointer(n);
        int rc = mlx_array_copy_int32(this, p, n, MLX.error());
        if (rc < 0) throw new IllegalStateException(MLX.lastError());
        int[] out = new int[rc];
        p.get(out);
        return out;
    }

    public float[] toFloatArray() {
        MlxArray f = dtype() == MLX.DTYPE_FLOAT32 ? this : MLX.astype(this, MLX.DTYPE_FLOAT32, deviceType(), deviceIndex());
        f.eval();
        int n = (int) f.size();
        FloatPointer p = new FloatPointer(n);
        int rc = mlx_array_copy_bytes(f, p, (long) n * 4, MLX.error());
        if (rc < 0) throw new IllegalStateException(MLX.lastError());
        float[] out = new float[n];
        p.get(out);
        if (f != this) f.close();
        return out;
    }

    public void close() {
        if (!isNull()) {
            mlx_array_free(this);
            setNull();
        }
    }
}
