# Stress Test Report

All tests were executed against the two formal `1.5.14` JARs:

- `org.bytedeco:mlx:1.5.14`
- `org.bytedeco:mlx-native:1.5.14:linux-x86_64`

Hardware: 13th Gen Intel Core i9-13900HX, 61 GiB RAM, NVIDIA GeForce RTX 4060 Laptop GPU, Ubuntu 26.04 LTS, Oracle GraalVM 25+37.1, CUDA 12.x / cuDNN 9.x, MLX 0.33.0.

## 1. Broad API stress (`examples/MlxApiStress.java`)

Command:

```sh
CUDA_HOME=/usr java --enable-native-access=ALL-UNNAMED \
  -cp examples:java/target/mlx-1.5.14.jar:native/target/mlx-native-1.5.14-linux-x86_64.jar:$HOME/.m2/repository/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar \
  MlxApiStress
```

Result:

```
CPU_API_OK
GPU_API_OK
SAFETENSORS_API_OK
API_STRESS_OK checks=286
```

Coverage includes factories (`fromFloatArray`, `ones`, `zeros`, `full`, `eye`, `arange`, `linspace`, `scalar`), elementwise ops (`add`, `subtract`, `multiply`, `divide`, `sigmoid`, `sin`, `cos`, `softmax`), reductions (`sum`, `mean`, `argmax`), shape ops (`reshape`, `transpose`, `slice`, `take`, `concatenate`, `concatenate3`, `stack`), matmul, linalg (`inv`, `det`, `solve`, `norm`), FFT (`fftn`/`ifftn` round-trip + `mlx_op_real`), fast transforms (`rmsNorm`, `rope`, `sdpa`), random key/uniform/normal, compile mode, memory limits, eval, and safetensors/npy save/load/bundle I/O.

Bugs found and fixed during stress:
- `mlx_fft_fftn` / `mlx_fft_ifftn` passed the `axes` array as the `n` transform-length shape; corrected to call the `fftn(a, axes, norm, stream)` overload.
- CUDA-specific upstream constraints documented (float64, linalg inv/det/solve, SDPA rank, RoPE rank).

## 2. Qwen3.5-0.8B GPU inference stress (`examples/MlxQwen35GpuStress.java`)

Local model: `/home/muller/图片/javacpp-mini-torch-aws/grid-sm89-work/models/Qwen3.5-0.8B` (488 safetensors tensors, 24 layers, hybrid Gated Delta Net + full gated attention every 4 layers, BF16 weights).

Command:

```sh
CUDA_HOME=/usr java --enable-native-access=ALL-UNNAMED -Xmx4g \
  -cp examples:java/target/mlx-1.5.14.jar:native/target/mlx-native-1.5.14-linux-x86_64.jar:$HOME/.m2/repository/org/bytedeco/javacpp/1.5.14/javacpp-1.5.14.jar \
  MlxQwen35GpuStress /path/to/Qwen3.5-0.8B 20 8
```

Result (20 prompts × 8 generated tokens):

```
bundle tensors=488 prefix=model.language_model. layers=24 fullAttnInterval=4
cached GPU weight tensors=320 active=0 cache=0
MLX=0.33.0 device=GPU prompts=20 tokens=8
GPU_STRESS_OK prompts=20 tokens=8 mean=535.0 ms p50=300 ms p95=1192 ms max=3341 ms peakMem=7486781776
```

First call includes CUDA kernel JIT compilation; subsequent prompts settle around 230–410 ms per prompt. No native linkage errors, no SIGSEGV, no resource leaks.

Issues found and fixed during GPU model stress:
- `MLX.concatenate3` with rank-2 `[seq, hidden]` projections: flattened q/k/v to `[seq, dim]` before concatenating along axis 1 for causal conv1d.
- GDN KV cache concatenation axis corrected from 2 to 1 to keep `[1, T, 256]` layout.
- Qwen3.5 gated full attention `q_proj` `[4096, 1024]` split into 8 heads × `(q | gate)` of 256, with `q_norm` applied to the query half and sigmoid gating; `k_proj` `[512, 1024]` is 2 heads × 256 with `k_norm` (no K gate).
- `mlx_fast_rope` called on rank-4 `[1, seq, heads, head_dim]` tensors, then reshaped back to `[seq, heads, head_dim]`.
- `greedy` last-token slice corrected to 2D `[n-1, 0] : [n, vocab]` for rank-2 logits; percentile index clamped for small prompt counts.
- Removed spurious sigmoid gate on K and extra scaling that caused degenerate EOS-only output (model implementation detail, not a binding bug).

## 3. Maven build & JUnit

```sh
mvn clean install
```

Succeeded end-to-end; JUnit tests (`MlxLifecycleTest`) passed. `jar tf` confirms the glue JAR contains only Java classes plus `org/bytedeco/mlx/include/mlx.h`, while the native classifier JAR contains all 10 `.so` binaries in `org/bytedeco/mlx/linux-x86_64/`.
