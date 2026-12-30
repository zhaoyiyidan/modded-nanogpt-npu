#!/usr/bin/env bash
set -eo pipefail
: "${CANN_ROOT:?Set CANN_ROOT to the CANN installation root}"
set +u
source "$CANN_ROOT/set_env.sh" >/dev/null
set -euo pipefail
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-$CANN_ROOT}"
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-$CANN_ROOT/aarch64-linux/lib64/cmake}"
script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
build_dir="$script_dir/build"
python_bin=$(command -v "${PYTHON:-python}")
cmake -S "$script_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$python_bin" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$build_dir"
cmake --build "$build_dir" --parallel 1
lib=libcodex_fused_softcap_ce_ops.so
[[ -s "$build_dir/$lib" ]] || { echo "Missing build output $lib" >&2; exit 2; }
cp "$build_dir/$lib" "$script_dir/$lib"
