# JavaCPP Presets for MLX

[![Maven Central](https://img.shields.io/badge/org.bytedeco-mlx-1.5.14-blue)](https://github.com/mullerhai/mlx-javacpp)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

JavaCPP bindings and ready-to-run GPU/CPU native binaries for **Apple MLX Core v0.33.0** (CUDA 12.x / cuDNN 9.x Linux x86_64 backend, plus CPU fallback). This release packages MLX behind a small, stable C ABI (`mlx.h`) so that Java code never has to parse C++ templates: JavaCPP parses the C header, generates `src/gen/java` bindings, and loads the bundled `libmlx_javacpp.so` shim over `libmlx.so`.

The distribution is **version 1.5.14** (formal release, no `-SNAPSHOT`) under Maven groupId `org.bytedeco` and consists of two JARs:

| Artifact | Contents |
| --- | --- |
| `org.bytedeco:mlx:1.5.14` | Java glue layer (`MLX`, `MlxArray`, `MlxHandle`, `QwenMlx`, JavaCPP generated `org.bytedeco.mlx.*`, preset, and `mlx.h` C ABI header) |
| `org.bytedeco:mlx-native:1.5.14:linux-x86_64` | CUDA-enabled `libmlx.so`, `libmlx_javacpp.so`, `libjnimlx.so`, `libopenblas.so`, `libcublas.so.12`, `libcublasLt.so.12`, `libcudnn.so.9`, `libgfortran.so.5`, `libquadmath.so.0`, `libgcc_s.so.1` under `org/bytedeco/mlx/linux-x86_64/` |

> **Note on large binaries:** `libmlx.so` (244 MB), `libcublasLt.so.12` (442 MB), and
> `libcublas.so.12` (105 MB) exceed GitHub's 100 MB per-file limit, so the `.so`
> files are **not committed to Git**. Build or stage them locally before
> `mvn clean install`; see [scripts/fetch_native.sh](scripts/fetch_native.sh) and
> [docs/BUILD.md](docs/BUILD.md). The Maven build validates their presence and
> produces the full native classifier JAR locally. CUDA 12.x / cuDNN 9.x can
> come directly from your system CUDA installation instead of being bundled.

## Repository layout

The layout is kept identical to the pre-translation workspace (`javacpp-mini-torch/mlx`):

```
.
├── pom.xml                         # parent POM, version 1.5.14, modules: java, native
├── java/pom.xml                    # JavaCPP parser + glue JAR (org.bytedeco:mlx)
├── native/pom.xml                  # platform classifier JAR (org.bytedeco:mlx-native)
├── src/
│   ├── gen/java/                   # JavaCPP-generated C ABI bindings
│   ├── main/cpp/mlx_shim.cpp       # C++20 C ABI implementation over mlx::core
│   ├── main/java/org/bytedeco/mlx/ # MLX, MlxArray, MlxHandle, QwenMlx, presets/mlx
│   ├── main/resources/org/bytedeco/mlx/include/mlx.h
│   └── test/java/org/bytedeco/mlx/ # self-contained JUnit tests
├── native/linux-x86_64/            # staged CUDA GPU/CPU native binaries (gitignored, >100 MB)
├── java/native/linux-x86_64/       # staged JNI/shim libraries for JavaCPP linking (gitignored)
├── scripts/build_native.sh         # native shim + runtime dependency staging script
├── scripts/fetch_native.sh         # stage locally built MLX + system CUDA libraries
├── tools/                          # reserved for translation tooling
├── docs/                           # build, API coverage, and stress documentation
└── examples/                       # GPU stress runners and model config/tokenizer samples
```

## Requirements

- Linux x86_64 with NVIDIA GPU (CUDA 12.x / cuDNN 9.x compatible driver), or CPU-only execution
- JDK 8+ (`--enable-native-access=ALL-UNNAMED` on JDK 22+ to silence FFM warnings)
- Maven 3.8+
- Set `CUDA_HOME=/usr` (or your CUDA toolkit root) when running CUDA JIT kernels or copying GPU tensors to Java arrays

## Quick start

```sh
mvn clean install
```

Then run on the GPU:

```sh
CUDA_HOME=/usr java --enable-native-access=ALL-UNNAMED -Xmx4g \
  -cp examples:java/target/mlx-1.5.14.jar:native/target/mlx-native-1.5.14-linux-x86_64.jar:$HOME/.m2/repository/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar \
  MlxApiStress
```

Maven coordinates:

```xml
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>mlx</artifactId>
  <version>1.5.14</version>
</dependency>
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>mlx-native</artifactId>
  <version>1.5.14</version>
  <classifier>linux-x86_64</classifier>
  <scope>runtime</scope>
</dependency>
```

## Java API example

```java
import org.bytedeco.javacpp.Loader;
import org.bytedeco.mlx.MLX;
import org.bytedeco.mlx.MlxArray;

public class HelloMlx {
    static { Loader.load(org.bytedeco.mlx.presets.mlx.class); }

    public static void main(String[] args) {
        MlxArray a = MLX.fromFloatArray(new float[]{1, 2, 3, 4, 5, 6}, new int[]{2, 3});
        MlxArray sum = MLX.sum(a, 1, false, MLX.DEVICE_GPU, 0);
        System.out.println(java.util.Arrays.toString(sum.toFloatArray())); // [6.0, 15.0]
        sum.close();
        a.close();
    }
}
```

`MLX.DEVICE_GPU` selects the CUDA stream; `MLX.DEVICE_CPU` selects the CPU stream. Every `MlxArray` and `MlxHandle` owns a native handle and should be closed with `.close()` (or used in a `try`/`finally` block).

## Stress testing

### Broad API coverage (CPU + GPU)

`examples/MlxApiStress.java` exercises 286 checks covering array factories, unary/binary ops, reductions, shape manipulation, matmul, linalg (`inv`/`det`/`solve`/`norm`), FFT (`fftn`/`ifftn` + real part), fast transforms (`rmsNorm`, `rope`, `sdpa`), random sampling, compile/memory controls, and safetensors/npy I/O:

```
CPU_API_OK
GPU_API_OK
SAFETENSORS_API_OK
API_STRESS_OK checks=286
```

### Qwen3.5-0.8B GPU inference stress

`examples/MlxQwen35GpuStress.java` runs the hybrid Qwen3.5 architecture (Gated Delta Net linear attention + full gated attention with SDPA/RoPE/RMSNorm) directly on the GPU from a local safetensors model directory:

```sh
CUDA_HOME=/usr java --enable-native-access=ALL-UNNAMED -Xmx4g \
  -cp examples:java/target/mlx-1.5.14.jar:native/target/mlx-native-1.5.14-linux-x86_64.jar:$HOME/.m2/repository/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar \
  MlxQwen35GpuStress /path/to/Qwen3.5-0.8B 20 8
```

Verified on an NVIDIA GeForce RTX 4060 Laptop GPU with 20 prompts × 8 generated tokens: `GPU_STRESS_OK`, mean 535 ms, p50 300 ms, p95 1192 ms, no native linkage errors. See [docs/STRESS.md](docs/STRESS.md) for details and [docs/API_COVERAGE.md](docs/API_COVERAGE.md) for the full C ABI list.

## Documentation

- [docs/BUILD.md](docs/BUILD.md) — rebuilding the native shim, JavaCPP code generation, and Maven modules
- [docs/API_COVERAGE.md](docs/API_COVERAGE.md) — C ABI surface and Java facade mapping
- [docs/STRESS.md](docs/STRESS.md) — GPU stress methodology and measured results

## Upstream

Based on [Apple MLX](https://github.com/ml-explore/mlx) v0.33.0 (`4c6d207f4632606d12113efbb8cc4496fcf1b1c6`), with CUDA backend enabled for Linux x86_64. Licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
