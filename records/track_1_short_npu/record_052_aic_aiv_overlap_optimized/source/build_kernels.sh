#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${CANN_ROOT:?Set CANN_ROOT and source its set_env.sh first}"

ce=custom_op/fused_softcap_ce
lib=libcodex_fused_softcap_ce_ops.so
# Use the same CE build as the measured run when available in this checkout.
ce_sha256=4295cd8d4b5bda28d2461da7fc1557ebbb91bf7f26b1b8987b9961635fe58f90
if [[ ! -s "$ce/$lib" ]]; then
    for record in record_050_cautious_wd_adam_optimized record_051_fp32_master_spectral_normuon_optimized; do
        candidate="../../$record/source/$ce/$lib"
        [[ -s "$candidate" ]] || continue
        if printf '%s  %s\n' "$ce_sha256" "$candidate" | sha256sum --check --status; then
            cp "$candidate" "$ce/$lib"
            break
        fi
    done
    if [[ ! -s "$ce/$lib" ]]; then
        bash "$ce/build.sh"
    fi
fi

A="${A:-$CANN_ROOT/aarch64-linux/asc}"
G="${G:-$CANN_ROOT/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc/common/catlass/include/catlass}"
mkdir -p build
read -ra ops < kernels.txt
(( ${#ops[@]} > 0 )) || { echo "Empty kernel list" >&2; exit 2; }
for op in "${ops[@]}"; do
    lib="build/lib$op.so"
    if [[ ! -s "$lib" || "$op.asc" -nt "$lib" ]]; then
        bisheng -x asc -std=c++17 -O2 -fPIC -shared --npu-arch=dav-2201 \
            -I"$G/.." -I"$A/include" "$op.asc" -L"$CANN_ROOT/aarch64-linux/lib64" \
            -lascendcl -lascendc_runtime -ltiling_api -lregister -lplatform -lunified_dlog \
            -lgraph_base -ldl -lm -o "$lib"
    fi
    [[ -s "$lib" ]] || { echo "Missing build output $lib" >&2; exit 2; }
done
