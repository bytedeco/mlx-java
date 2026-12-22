# Build Guide

## Artifacts

`mvn clean install` builds and installs three Maven artifacts, all under `org.bytedeco` and version `1.5.14`:

1. `org.bytedeco:mlx-parent:1.5.14` (POM aggregator)
2. `org.bytedeco:mlx:1.5.14` — Java glue JAR (Java classes + `mlx.h` header only, no `.so` files)
3. `org.bytedeco:mlx-native:1.5.14:linux-x86_64` — native platform classifier JAR containing all `.so` runtime libraries

The glue JAR's `java/pom.xml` stages the native libraries into `target/test-classes/org/bytedeco/mlx/linux-x86_64/` for JUnit tests, but excludes them from the published glue JAR. At runtime JavaCPP's `Loader.load(org.bytedeco.mlx.presets.mlx.class)` extracts the `.so` files from the classifier JAR into its cache directory and prepends that directory to the linker search path.

## Generated Java sources

`src/main/resources/org/bytedeco/mlx/include/mlx.h` declares 95 C ABI functions using only POD types (`int32_t`, `float`, `double`, `size_t`, opaque struct pointers). The JavaCPP Maven plugin parses this header and writes the generated Java bindings into `src/gen/java/org/bytedeco/mlx/` (identical to the pre-translation source layout). Do not hand-edit `src/gen/java`; regenerate with:

```sh
cd java && mvn generate-sources
```

## Rebuilding the native C ABI shim

`src/main/cpp/mlx_shim.cpp` is a C++20 implementation of `mlx.h` over `mlx::core`. It converts exceptions into `mlx_error` messages and returns `nullptr` on failure. The shim is compiled into `libmlx_javacpp.so`, which links against `libmlx.so` with `-Wl,-rpath,'$ORIGIN'`.

To rebuild/refresh native binaries from an MLX build tree:

```sh
scripts/build_native.sh <MLX_HOME> <LINKDIR> linux-x86_64
```

The script copies `libmlx.so`, `libmlx_javacpp.so`, `libjnimlx.so`, `libopenblas.so`, and CUDA/cuDNN runtime dependencies into `<LINKDIR>` (normally `native/linux-x86_64`). The working directory's `native/linux-x86_64/` and `java/native/linux-x86_64/` directories are gitignored because `libmlx.so` (244 MB), `libcublasLt.so.12` (442 MB), and `libcublas.so.12` (105 MB) exceed GitHub's 100 MB per-file limit. After cloning, run:

```sh
MLX_SO=/path/to/libmlx.so scripts/fetch_native.sh
mvn clean install
```

`scripts/fetch_native.sh` stages `libmlx.so` and copies CUDA 12.x / cuDNN 9.x / OpenBLAS runtime libraries from the local system (`CUDA_LIB`, `CUDNN_LIB`, `OPENBLAS_LIB`) into `native/linux-x86_64/`. Alternatively, `scripts/build_native.sh <MLX_HOME> <LINKDIR> linux-x86_64` compiles `libmlx_javacpp.so` from `src/main/cpp/mlx_shim.cpp` and stages all dependencies.

## Running JUnit tests

The test suite (`src/test/java/org/bytedeco/mlx/MlxLifecycleTest.java`) is self-contained: it creates a synthetic safetensors file in a temp directory and validates tensor lifecycle and bundle loading. Surefire runs with `--enable-native-access=ALL-UNNAMED` and `mlx.native.library.path` pointing at `native/linux-x86_64`.

```sh
mvn clean install
```

## Running examples

Compile against the installed JARs:

```sh
CP=examples:java/target/mlx-1.5.14.jar:native/target/mlx-native-1.5.14-linux-x86_64.jar:$HOME/.m2/repository/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar
javac -cp "$CP" -d /tmp/mlx-examples examples/MlxApiStress.java examples/MlxQwen35GpuStress.java
CUDA_HOME=/usr java --enable-native-access=ALL-UNNAMED -Xmx4g -cp "/tmp/mlx-examples:$CP" MlxApiStress
CUDA_HOME=/usr java --enable-native-access=ALL-UNNAMED -Xmx4g -cp "/tmp/mlx-examples:$CP" MlxQwen35GpuStress <modelDir> 20 8
```

`CUDA_HOME` is required by MLX's CUDA JIT compiler when compiling kernels or transferring GPU tensors into Java arrays. Pure lazy GPU graph construction does not require it, but benchmarks do.
