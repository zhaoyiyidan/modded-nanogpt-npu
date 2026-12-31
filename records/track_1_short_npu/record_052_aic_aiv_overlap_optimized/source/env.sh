#!/usr/bin/env bash

if [[ -z "${CANN_ROOT:-}" ]]; then
  for candidate in "${ASCEND_TOOLKIT_HOME:-}" /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann-8.5.0 /usr/local/Ascend/ascend-toolkit; do
    if [[ -n "$candidate" && -f "$candidate/set_env.sh" ]]; then
      CANN_ROOT="$candidate"
      break
    fi
  done
fi
: "${CANN_ROOT:?Set CANN_ROOT to the CANN installation root}"
export CANN_ROOT
set +u
source "$CANN_ROOT/set_env.sh" >/dev/null
set -euo pipefail
export DATA_PATH="${DATA_PATH:-$(cd ../../.. && pwd -P)}"

export R50_MODE="$(tr -d '\r\n' < source/mode.txt)"
export R50_SEED="${R50_SEED:-20261222}"
export R50_DACT=0
export PYTHONPATH="$PWD/source${PYTHONPATH:+:$PYTHONPATH}"

for split in train val; do
    shards=("$DATA_PATH"/data/fineweb10B/fineweb_${split}_*.bin)
    if [[ ! -f "${shards[0]}" ]]; then
        echo "Missing fineweb_${split}_*.bin under DATA_PATH/data/fineweb10B/" >&2
        return 2
    fi
done

bash source/build_kernels.sh
