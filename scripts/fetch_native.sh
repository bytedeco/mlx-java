#!/bin/sh
# Download the CUDA-enabled Linux x86_64 native runtime libraries for
# org.bytedeco:mlx-native:1.5.14:linux-x86_64 (or build them locally).
#
# The shared libraries are intentionally not committed to Git because
# libmlx.so (244 MB), libcublasLt.so.12 (442 MB), and libcublas.so.12 (105 MB)
# exceed GitHub's 100 MB file size limit. CUDA 12.x / cuDNN 9.x are provided
# by the local CUDA toolkit installation and are resolved at runtime.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/native/linux-x86_64}"
STAGE="${2:-$ROOT/java/native/linux-x86_64}"
mkdir -p "$DEST" "$STAGE"

MLX_SO="${MLX_SO:-}"
CUDA_LIB="${CUDA_LIB:-/usr/lib/x86_64-linux-gnu}"
CUDNN_LIB="${CUDNN_LIB:-/usr/lib/x86_64-linux-gnu}"
OPENBLAS_LIB="${OPENBLAS_LIB:-$CUDA_LIB}"

need() {
  if [ ! -f "$1" ]; then
    echo "ERROR: missing required native library: $1" >&2
    echo "Set MLX_SO / CUDA_LIB / CUDNN_LIB / OPENBLAS_LIB or run scripts/build_native.sh <MLX_HOME> <LINKDIR> linux-x86_64" >&2
    exit 1
  fi
}

# The MLX C++ core library built with MLX_BUILD_CUDA=ON.
if [ -z "$MLX_SO" ]; then
  for candidate in \
      "$DEST/libmlx.so" \
      "$HOME/.m2/repository/org/bytedeco/mlx-native/1.5.14/libmlx.so" \
      "/usr/local/lib/libmlx.so"; do
    if [ -f "$candidate" ]; then MLX_SO="$candidate"; break; fi
  done
fi
need "${MLX_SO:-$DEST/libmlx.so}"
cp -f "$MLX_SO" "$DEST/libmlx.so"
cp -f "$MLX_SO" "$STAGE/libmlx.so"

# CUDA runtime dependencies (system-installed CUDA 12.x).
for lib in libcublas.so.12 libcublasLt.so.12; do
  if [ -f "$CUDA_LIB/$lib" ]; then cp -f "$CUDA_LIB/$lib" "$DEST/$lib"; fi
done
if [ -f "$CUDNN_LIB/libcudnn.so.9" ]; then cp -f "$CUDNN_LIB/libcudnn.so.9" "$DEST/libcudnn.so.9"; fi

# OpenBLAS and small GCC runtime dependencies.
for lib in libopenblas.so libgfortran.so.5 libquadmath.so.0 libgcc_s.so.1; do
  if [ -f "$OPENBLAS_LIB/$lib" ]; then cp -f "$OPENBLAS_LIB/$lib" "$DEST/$lib"; fi
done

echo "Native libraries staged in $DEST"
echo "To produce mlx-native-1.5.14-linux-x86_64.jar run: mvn clean install"
