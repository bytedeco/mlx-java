package org.bytedeco.mlx.presets;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.LoadEnabled;
import org.bytedeco.javacpp.annotation.Platform;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.tools.Info;
import org.bytedeco.javacpp.tools.InfoMap;
import org.bytedeco.javacpp.tools.InfoMapper;

import java.util.List;

/** JavaCPP preset for the clean C ABI exposed by the MLX shim. */
@Properties(
    value = @Platform(
        value = {"linux", "macosx"},
        compiler = "cpp11",
        include = "<mlx.h>",
        link = {"mlx"}
    ),
    target = "org.bytedeco.mlx",
    global = "org.bytedeco.mlx.global.mlx"
)
public class mlx implements LoadEnabled, InfoMapper {
    @Override public void init(ClassProperties properties) {
        List<String> preload = properties.get("platform.preload");
        String platform = properties.getProperty("platform", "");
        if (platform.startsWith("linux")) {
            addIfAbsent(preload, "mlx.so");
            addIfAbsent(properties.get("platform.link"), "mlx_javacpp");
            addIfAbsent(preload, "openblas.so");
        } else if (platform.startsWith("macosx")) {
            addIfAbsent(preload, "mlx.dylib");
            addIfAbsent(properties.get("platform.link"), "mlx_javacpp");
        }
    }

    private static void addIfAbsent(List<String> list, String value) {
        if (!list.contains(value)) list.add(value);
    }

    @Override public void map(InfoMap infoMap) {
        infoMap.put(new Info("mlx_dtype_code", "mlx_device_type", "mlx_compile_mode", "mlx_fft_norm").cppTypes());
    }
}
