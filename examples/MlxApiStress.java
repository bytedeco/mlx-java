import org.bytedeco.javacpp.Loader;
import org.bytedeco.mlx.MLX;
import org.bytedeco.mlx.MlxArray;
import org.bytedeco.mlx.MlxHandle;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import static org.bytedeco.mlx.global.mlx.*;

/**
 * Broad API coverage stress for the MLX JavaCPP C ABI (CPU and GPU).
 * Exercises factories, unary/binary ops, reductions, shape ops, fast
 * transforms (SDPA / RoPE / RMSNorm), linalg, FFT, random, compile,
 * memory controls, and safetensors I/O.
 */
public class MlxApiStress {
    static { Loader.load(org.bytedeco.mlx.presets.mlx.class); }

    private static int checks = 0;
    private static final int[] DEVICES = {MLX.DEVICE_CPU, MLX.DEVICE_GPU};

    private static void check(boolean ok, String label) {
        checks++;
        if (!ok) throw new AssertionError("FAILED: " + label);
    }

    private static void near(float[] actual, float[] expected, float tol, String label) {
        check(actual.length == expected.length, label + " length");
        for (int i = 0; i < expected.length; i++) {
            check(Math.abs(actual[i] - expected[i]) <= tol,
                    label + "[" + i + "] expected=" + expected[i] + " actual=" + actual[i]);
        }
    }

    private static void runDevice(int dev) {
        String tag = dev == MLX.DEVICE_GPU ? "GPU" : "CPU";
        check(MLX.version().startsWith("0.33"), tag + " version");

        // Factories + introspection
        MlxArray a = MLX.fromFloatArray(new float[]{1, 2, 3, 4, 5, 6}, new int[]{2, 3});
        MlxArray b = MLX.ones(new int[]{2, 3}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray z = MLX.zeros(new int[]{2, 3}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray f = MLX.full(new int[]{2, 3}, 2.0, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray eye = MLX.eye(3, 3, 0, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray ar = MLX.arange(0, 5, 1, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray ls = MLX.linspace(0, 4, 5, dev, 0);
        MlxArray sc = MLX.scalar(3.5, MLX.DTYPE_FLOAT32);
        check(Arrays.equals(a.shape(), new int[]{2, 3}), tag + " shape");
        check(a.size() == 6 && a.ndim() == 2 && a.itemsize() == 4, tag + " introspection");
        check(Arrays.equals(eye.toFloatArray(), new float[]{1,0,0, 0,1,0, 0,0,1}), tag + " eye");
        near(ar.toFloatArray(), new float[]{0,1,2,3,4}, 1e-5f, tag + " arange");
        near(ls.toFloatArray(), new float[]{0,1,2,3,4}, 1e-5f, tag + " linspace");
        near(MLX.add(a, b, dev, 0).toFloatArray(), new float[]{2,3,4,5,6,7}, 1e-5f, tag + " add");
        near(MLX.subtract(a, b, dev, 0).toFloatArray(), new float[]{0,1,2,3,4,5}, 1e-5f, tag + " subtract");
        near(MLX.multiply(a, f, dev, 0).toFloatArray(), new float[]{2,4,6,8,10,12}, 1e-5f, tag + " multiply");
        near(MLX.divide(f, b, dev, 0).toFloatArray(), new float[]{2,2,2,2,2,2}, 1e-5f, tag + " divide");
        near(MLX.add(a, 1.0, dev, 0).toFloatArray(), new float[]{2,3,4,5,6,7}, 1e-5f, tag + " add scalar");
        near(MLX.multiply(a, 2.0, dev, 0).toFloatArray(), new float[]{2,4,6,8,10,12}, 1e-5f, tag + " mul scalar");
        near(MLX.sum(a, 1, false, dev, 0).toFloatArray(), new float[]{6,15}, 1e-5f, tag + " sum");
        near(MLX.mean(a, 1, false, dev, 0).toFloatArray(), new float[]{2,5}, 1e-5f, tag + " mean");
        MlxArray sm = MLX.softmax(a, 1, true, dev, 0);
        near(MLX.sum(sm, 1, false, dev, 0).toFloatArray(), new float[]{1,1}, 1e-5f, tag + " softmax");
        sm.close();
        near(MLX.sigmoid(z, dev, 0).toFloatArray(), new float[]{0.5f,0.5f,0.5f,0.5f,0.5f,0.5f}, 1e-5f, tag + " sigmoid");
        near(MLX.sin(z, dev, 0).toFloatArray(), new float[6], 1e-6f, tag + " sin");
        near(MLX.cos(z, dev, 0).toFloatArray(), new float[]{1,1,1,1,1,1}, 1e-6f, tag + " cos");
        MlxArray sc16 = MLX.astype(sc, MLX.DTYPE_FLOAT16, dev, 0);
        near(MLX.astype(sc16, MLX.DTYPE_FLOAT32, dev, 0).toFloatArray(), new float[]{3.5f}, 1e-3f, tag + " astype");
        sc16.close();
        check(Arrays.equals(MLX.copy(a, dev, 0).shape(), new int[]{2,3}), tag + " copy");
        check(Arrays.equals(MLX.transpose(a, dev, 0).shape(), new int[]{3,2}), tag + " transpose");
        check(Arrays.equals(MLX.reshape(a, new int[]{3, 2}, dev, 0).shape(), new int[]{3,2}), tag + " reshape");
        near(MLX.slice(a, new int[]{0,0}, new int[]{1,2}, null, dev, 0).toFloatArray(),
                new float[]{1,2}, 1e-5f, tag + " slice");
        check(Arrays.equals(MLX.argmax(a, 1, false, dev, 0).toIntArray(), new int[]{2,2}), tag + " argmax");
        MlxArray idx = MLX.fromIntArray(new int[]{0, 2});
        MlxArray taken = MLX.take(a, idx, 1, dev, 0);
        near(taken.toFloatArray(), new float[]{1,4,3,6}, 1e-5f, tag + " take");
        taken.close();
        idx.close();
        check(Arrays.equals(MLX.concatenate(new MlxArray[]{a, b}, 0, dev, 0).shape(), new int[]{4,3}), tag + " concatenate");
        check(Arrays.equals(MLX.concatenate3(a, b, f, 0, dev, 0).shape(), new int[]{6,3}), tag + " concatenate3");
        check(Arrays.equals(MLX.stack(new MlxArray[]{a, b}, 0, dev, 0).shape(), new int[]{2,2,3}), tag + " stack");

        // Matmul and linalg
        MlxArray m = MLX.fromFloatArray(new float[]{1,2,3,4}, new int[]{2,2});
        near(MLX.matmul(m, m, dev, 0).toFloatArray(), new float[]{7,10,15,22}, 1e-5f, tag + " matmul");
        MlxArray q = MLX.fromFloatArray(new float[]{2,0,0,3}, new int[]{2,2});
        MlxArray qinv = callLinalgInv(q, MLX.DEVICE_CPU);
        near(qinv.toFloatArray(), new float[]{0.5f,0,0,1f/3f}, 1e-5f, tag + " linalg inv");
        qinv.close();
        MlxArray qdet = callLinalgDet(q, MLX.DEVICE_CPU);
        near(qdet.toFloatArray(), new float[]{6f}, 1e-4f, tag + " linalg det");
        qdet.close();
        // linalg::inv/det/solve are CPU-only in upstream MLX CUDA backend.
        int ld = MLX.DEVICE_CPU;
        MlxArray sol = callLinalgSolve(q, MLX.fromFloatArray(new float[]{4, 9}, new int[]{2}), ld);
        near(sol.toFloatArray(), new float[]{2,3}, 1e-4f, tag + " linalg solve");
        MlxArray lnrm = callLinalgNorm(a, new int[]{1}, 2.0, dev);
        near(lnrm.toFloatArray(), new float[]{(float) Math.sqrt(14), (float) Math.sqrt(77)}, 1e-4f, tag + " linalg norm");

        // FFT
        MlxArray sig = MLX.fromFloatArray(new float[]{1,0,0,0}, new int[]{1,4});
        MlxArray spec = callFftn(sig, new int[]{1}, MLX.FFT_FORWARD, dev);
        check(spec.shape()[1] == 4, tag + " fft shape");
        MlxArray back = callIfftn(spec, new int[]{1}, MLX.FFT_BACKWARD, dev);
        near(toFloatArray(back), new float[]{0.25f,0,0,0}, 1e-4f, tag + " fft roundtrip");

        // Fast transforms
        MlxArray x = MLX.ones(new int[]{1, 2, 4, 8}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray w = MLX.ones(new int[]{8}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray rn = MLX.rmsNorm(x, w, 1e-5f, dev, 0);
        check(Arrays.equals(rn.shape(), new int[]{1,2,4,8}), tag + " rmsNorm");
        MlxArray ro = MLX.rope(x, 8, false, 10000.0f, 1.0f, 0, dev, 0);
        check(Arrays.equals(ro.shape(), new int[]{1,2,4,8}), tag + " rope");
        MlxArray sq = MLX.ones(new int[]{1, 2, 4, 8}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray sk = MLX.ones(new int[]{1, 2, 2, 8}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray sv = MLX.ones(new int[]{1, 2, 2, 8}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray att = MLX.sdpa(sq, sk, sv, 0.35f, -1, "causal", null, dev, 0);
        check(Arrays.equals(att.shape(), new int[]{1,2,4,8}), tag + " sdpa");
        sk.close(); sv.close(); sq.close(); att.close();

        // Random
        MlxArray key = MLX.randomKey(42);
        MlxArray u = MLX.randomUniform(key, new int[]{4}, MLX.DTYPE_FLOAT32, dev, 0);
        MlxArray n = MLX.randomNormal(key, new int[]{4}, MLX.DTYPE_FLOAT32, dev, 0);
        check(u.toFloatArray().length == 4 && n.toFloatArray().length == 4, tag + " random");
        key.close(); u.close(); n.close();

        // Compile / memory / eval
        MLX.compileMode(MLX.COMPILE_NO_SIMPLIFY);
        MLX.compileEnable();
        MLX.eval(a, b);
        check(MLX.activeMemory() >= 0 && MLX.cacheMemory() >= 0 && MLX.peakMemory() >= 0, tag + " memory");
        long limit = MLX.setMemoryLimit(0);
        MLX.setMemoryLimit(limit);
        long climit = MLX.setCacheLimit(0);
        MLX.setCacheLimit(climit);
        MLX.resetPeakMemory();
        MLX.clearCache();

        // Drop everything
        for (MlxArray arr : new MlxArray[]{a,b,z,f,eye,ar,ls,sc,m,q,sol,lnrm,sig,spec,back,x,w,rn,ro}) {
            if (!arr.isNull()) arr.close();
        }
        System.out.println(tag + "_API_OK");
    }

    private static MlxArray callFftn(MlxArray a, int[] axes, int norm, int dev) {
        return wrap(mlx_fft_fftn(a, new org.bytedeco.javacpp.IntPointer(axes), axes.length,
                norm, dev, 0, MLX.error()));
    }

    private static MlxArray callIfftn(MlxArray a, int[] axes, int norm, int dev) {
        return wrap(mlx_fft_ifftn(a, new org.bytedeco.javacpp.IntPointer(axes), axes.length,
                norm, dev, 0, MLX.error()));
    }

    private static MlxArray callLinalgInv(MlxArray a, int dev) {
        return wrap(mlx_linalg_inv(a, dev, 0, MLX.error()));
    }

    private static MlxArray callLinalgDet(MlxArray a, int dev) {
        return wrap(mlx_linalg_det(a, dev, 0, MLX.error()));
    }

    private static MlxArray callLinalgSolve(MlxArray a, MlxArray b, int dev) {
        return wrap(mlx_linalg_solve(a, b, dev, 0, MLX.error()));
    }

    private static MlxArray callLinalgNorm(MlxArray a, int[] axes, double ord, int dev) {
        return wrap(mlx_linalg_norm(a, new org.bytedeco.javacpp.IntPointer(axes), axes.length,
                0, ord, dev, 0, MLX.error()));
    }

    private static MlxArray wrap(org.bytedeco.javacpp.Pointer p) {
        if (p == null || p.isNull()) throw new IllegalStateException(MLX.lastError());
        return new MlxArray(p);
    }

    private static float[] toFloatArray(MlxArray a) {
        MlxArray cast = callAstype(a, MLX.DTYPE_COMPLEX64);
        return realPart(cast);
    }

    private static MlxArray callAstype(MlxArray a, int dt) {
        return wrap(mlx_op_astype(a, dt, a.deviceType(), a.deviceIndex(), MLX.error()));
    }

    private static float[] realPart(MlxArray c) {
        MlxArray r = wrap(mlx_op_real(c, c.deviceType(), c.deviceIndex(), MLX.error()));
        float[] out = r.toFloatArray();
        r.close(); c.close();
        return out;
    }

    private static void runSafetensors() throws Exception {
        Path temp = Files.createTempFile("mlx-api-stress-", ".safetensors");
        try {
            String header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
            byte[] hb = header.getBytes(StandardCharsets.UTF_8);
            long padded = ((hb.length + 7) / 8) * 8;
            ByteBuffer buf = ByteBuffer.allocate(8 + (int) padded + 16).order(ByteOrder.LITTLE_ENDIAN);
            buf.putLong(padded).put(hb);
            while (buf.position() < 8 + padded) buf.put((byte) 0x20);
            for (float v : new float[]{1,2,3,4}) buf.putFloat(v);
            Files.write(temp, buf.array());
            String path = temp.toString();
            check(MLX.numTensors(path) == 1, "safetensors count");
            check(MLX.tensorNames(path).contains("w"), "safetensors names");
            MlxArray loaded = MLX.loadSafetensors(path, "w", MLX.DEVICE_GPU, 0);
            near(loaded.toFloatArray(), new float[]{1,2,3,4}, 1e-6f, "safetensors load");
            MLX.save(path + ".npy", loaded);
            MlxArray reloaded = MLX.load(path + ".npy", MLX.DEVICE_CPU, 0);
            near(reloaded.toFloatArray(), new float[]{1,2,3,4}, 1e-6f, "safetensors save/load");
            MlxHandle bundle = MLX.loadSafetensorsBundle(path, MLX.DEVICE_GPU, 0);
            check(bundle.size() == 1 && bundle.has("w"), "safetensors bundle");
            MlxArray bw = bundle.get("w", MLX.DEVICE_GPU, 0);
            near(bw.toFloatArray(), new float[]{1,2,3,4}, 1e-6f, "safetensors bundle get");
            bw.close(); bundle.close(); loaded.close(); reloaded.close();
            Files.deleteIfExists(java.nio.file.Paths.get(path + ".npy"));
            System.out.println("SAFETENSORS_API_OK");
        } finally {
            Files.deleteIfExists(temp);
        }
    }

    public static void main(String[] args) throws Exception {
        for (int dev : DEVICES) runDevice(dev);
        runSafetensors();
        System.out.println("API_STRESS_OK checks=" + checks);
    }
}
