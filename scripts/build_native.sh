#!/bin/sh
set -eu

MLX_HOME="$1"
LINKDIR="$2"
PLATFORM="$3"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHIM_SRC="$ROOT/src/main/cpp/mlx_shim.cpp"
BUILD_DIR="${MLX_BUILD_DIR:-$ROOT/target/mlx-native-build}"
INSTALL_DIR="${MLX_INSTALL_DIR:-$ROOT/target/mlx-native-install}"

HOST_CPU="$(uname -m)"
case "$PLATFORM" in
  linux-x86_64)
    EXTRA="-DMLX_BUILD_CUDA=ON \
      -DFETCHCONTENT_SOURCE_DIR_CCCL=$ROOT/../third_party/mlx-deps/cccl-v3.1.3 \
      -DFETCHCONTENT_SOURCE_DIR_NVTX3=$ROOT/../third_party/mlx-deps/NVTX-3.1.1 \
      -DFETCHCONTENT_SOURCE_DIR_CUDNN=$ROOT/../third_party/mlx-deps/cudnn-frontend-1.16.0 \
      -DFETCHCONTENT_SOURCE_DIR_CUTLASS=$ROOT/../third_party/mlx-deps/cutlass-4.4.2 \
      -DCUDNN_INCLUDE_PATH=$HOME/miniconda3/lib/python3.13/site-packages/nvidia/cudnn/include \
      -DCUDNN_LIBRARY_PATH=$HOME/miniconda3/lib/python3.13/site-packages/nvidia/cudnn/lib"
    ;;
  macosx-arm64|macosx-x86_64) EXTRA="-DMLX_BUILD_METAL=ON";;
  *) EXTRA="";;
esac

# BLAS/LAPACK paths are intentionally local to this workspace so the build
# does not depend on system development packages.
OPENBLAS_ROOT="$(cd "$ROOT/../openblas/cppbuild/$PLATFORM" && pwd)"
FMT_ROOT="$(cd "$ROOT/../third_party/mlx-deps/fmt-12.1.0" && pwd)"
JSON_ROOT="$(cd "$ROOT/../third_party/mlx-deps/json-3.11.3" && pwd)"

cmake -S "$MLX_HOME" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF \
  -DMLX_BUILD_PYTHON_BINDINGS=OFF -DMLX_BUILD_PYTHON_STUBS=OFF \
  -DMLX_BUILD_CPU=ON \
  -DBUILD_SHARED_LIBS=ON -DMLX_EXPORT_ALL_SYMBOLS=ON \
  -DFETCHCONTENT_SOURCE_DIR_FMT="$FMT_ROOT" \
  -DFETCHCONTENT_SOURCE_DIR_JSON="$JSON_ROOT" \
  -DBLA_VENDOR=OpenBLAS \
  -DBLAS_LIBRARIES="$OPENBLAS_ROOT/lib/libopenblas.so" \
  -DLAPACK_LIBRARIES="$OPENBLAS_ROOT/lib/libopenblas.so" \
  -DLAPACK_INCLUDE_DIRS="$OPENBLAS_ROOT/include" \
  -DBLAS_INCLUDE_DIRS="$OPENBLAS_ROOT/include" \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
  $EXTRA

cmake --build "$BUILD_DIR" --parallel "${MLX_BUILD_JOBS:-4}" --target mlx

mkdir -p "$LINKDIR"
cp -f "$BUILD_DIR/libmlx.so" "$LINKDIR/" 2>/dev/null || true
cp -f "$BUILD_DIR/libmlx.dylib" "$LINKDIR/" 2>/dev/null || true
cp -f "$OPENBLAS_ROOT/lib/libopenblas.so" "$LINKDIR/" 2>/dev/null || true
cp -f /usr/lib/x86_64-linux-gnu/libcublas.so.12 "$LINKDIR/" 2>/dev/null || true
cp -f /usr/lib/x86_64-linux-gnu/libcublasLt.so.12 "$LINKDIR/" 2>/dev/null || true
cp -f "$HOME/miniconda3/lib/python3.13/site-packages/nvidia/cudnn/lib/libcudnn.so.9" "$LINKDIR/" 2>/dev/null || true
cp -f "$OPENBLAS_ROOT/lib/libgfortran.so.5" "$LINKDIR/" 2>/dev/null || true
cp -f "$OPENBLAS_ROOT/lib/libquadmath.so.0" "$LINKDIR/" 2>/dev/null || true
cp -f "$OPENBLAS_ROOT/lib/libgcc_s.so.1" "$LINKDIR/" 2>/dev/null || true

if [ "$PLATFORM" = "macosx-arm64" ] || [ "$PLATFORM" = "macosx-x86_64" ]; then
  install_name_tool -id @loader_path/libmlx.dylib "$LINKDIR/libmlx.dylib" 2>/dev/null || true
fi

# Compile the C ABI shim into a separate shared library. It links to libmlx
# through its absolute stage path during build; JavaCPP prepends preloadPaths
# so the runtime resolves it from the extracted classifier jar.
SHIM_CMD=""
if command -v clang++ >/dev/null 2>&1; then SHIM_CMD=clang++; else SHIM_CMD=g++; fi
INCLUDES="-I$ROOT/src/main/resources/org/bytedeco/mlx/include -I$MLX_HOME -I$BUILD_DIR/include"
if [ -d "$BUILD_DIR/_deps/metal_cpp-src" ]; then INCLUDES="$INCLUDES -I$BUILD_DIR/_deps/metal_cpp-src"; fi
case "$PLATFORM" in
  linux-x86_64)
    "$SHIM_CMD" -std=c++20 -O2 -fPIC -shared "$SHIM_SRC" $INCLUDES \
      -L"$LINKDIR" -lmlx -Wl,-rpath,'$ORIGIN' -o "$LINKDIR/libmlx_javacpp.so"
    ;;
  *)
    "$SHIM_CMD" -std=c++20 -O2 -fPIC -dynamiclib "$SHIM_SRC" $INCLUDES \
      -L"$LINKDIR" -lmlx -o "$LINKDIR/libmlx_javacpp.dylib"
    install_name_tool -change @loader_path/libmlx.dylib @loader_path/libmlx.dylib \
      "$LINKDIR/libmlx_javacpp.dylib" 2>/dev/null || true
    install_name_tool -id @loader_path/libmlx_javacpp.dylib \
      "$LINKDIR/libmlx_javacpp.dylib" 2>/dev/null || true
    ;;
esac

echo "mlx native staged in $LINKDIR"
