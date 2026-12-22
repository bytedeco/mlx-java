package org.bytedeco.mlx;

import org.bytedeco.javacpp.*;
import static org.bytedeco.mlx.global.mlx.*;

/** Handle for a loaded safetensors bundle. */
public class MlxHandle extends mlx_handle {
    static { Loader.load(org.bytedeco.mlx.presets.mlx.class); }

    public MlxHandle(Pointer p) { super(p); }

    public boolean has(String name) {
        return mlx_io_bundle_has(this, new BytePointer(name)) != 0;
    }

    public int size() { return (int) mlx_io_bundle_size(this); }

    public MlxArray get(String name, int device, int index) {
        Pointer p = mlx_io_bundle_get(this, new BytePointer(name), device, index, MLX.error());
        if (p == null || p.isNull()) throw new IllegalStateException(MLX.lastError());
        return new MlxArray(p);
    }

    public void close() {
        if (!isNull()) {
            mlx_handle_free(this);
            setNull();
        }
    }
}
