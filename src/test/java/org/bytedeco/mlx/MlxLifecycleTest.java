package org.bytedeco.mlx;

import org.bytedeco.javacpp.Loader;
import org.junit.Test;
import java.util.Arrays;
import static org.junit.Assert.*;

public class MlxLifecycleTest {
    static { Loader.load(org.bytedeco.mlx.presets.mlx.class); }

    @Test public void basicTensorLifecycle() {
        assertTrue(MLX.version().startsWith("0.33"));
        MlxArray a = MLX.fromFloatArray(new float[]{1,2,3,4,5,6}, new int[]{2,3});
        assertArrayEquals(new int[]{2,3}, a.shape());
        assertArrayEquals(new float[]{6f,15f}, MLX.sum(a, 1, false, MLX.DEVICE_CPU, 0).toFloatArray(), 1e-5f);
        a.close();
        assertTrue(a.isNull());
    }

    @Test public void safetensorsBundleLifecycle() throws java.io.IOException {
        // Verify bundle loading with a small synthetic safetensors file created in
        // the test itself so the test suite is fully self-contained.
        java.nio.file.Path temp = null;
        try {
            temp = java.nio.file.Files.createTempFile("mlx-lifecycle-", ".safetensors");
            writeSyntheticSafetensors(temp);
            MlxHandle bundle = MLX.loadSafetensorsBundle(temp.toString(), MLX.DEVICE_CPU, 0);
            assertEquals(1, bundle.size());
            assertTrue(bundle.has("weight"));
            MlxArray w = bundle.get("weight", MLX.DEVICE_CPU, 0);
            assertArrayEquals(new int[]{2, 2}, w.shape());
            assertArrayEquals(new float[]{1f, 2f, 3f, 4f}, w.toFloatArray(), 1e-6f);
            w.close();
            bundle.close();
            assertTrue(bundle.isNull());
        } catch (java.io.IOException e) {
            throw new RuntimeException(e);
        } finally {
            if (temp != null) java.nio.file.Files.deleteIfExists(temp);
        }
    }

    private static void writeSyntheticSafetensors(java.nio.file.Path path) throws java.io.IOException {
        String header = "{\"weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
        byte[] hb = header.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        long padded = ((hb.length + 7) / 8) * 8;
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(8 + (int) padded + 16)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buf.putLong(padded);
        buf.put(hb);
        while (buf.position() < 8 + padded) buf.put((byte) 0x20);
        for (float f : new float[]{1f, 2f, 3f, 4f}) buf.putFloat(f);
        java.nio.file.Files.write(path, buf.array());
    }
}
