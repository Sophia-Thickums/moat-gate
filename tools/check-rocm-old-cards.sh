#!/usr/bin/env bash
# check-rocm-old-cards.sh — is the old-card (gfx900) ROCm capability still there?
#
# The capability depends on three things staying true:
#   1. ROCm + hipblas installed at /opt/rocm
#   2. rocBLAS carrying gfx900 Tensile payloads (grafted in from the 7.2 container;
#      a rocBLAS update replaces the library directory and silently removes them)
#   3. a HIP kernel and a GEMM actually producing right answers on each gfx900 card
#
# A kernel upgrade or a rocBLAS update can break this without any error message
# anywhere. This script is the bell: run it after any system update, and after
# any ROCm change.
set -u
PAYLOAD_DIR=/opt/rocm/lib/rocblas/library
BACKUP=/opt/rocm-gfx900-payloads-backup
TOOLS="$(cd "$(dirname "$0")" && pwd)"
fail=0

n=$(ls "$PAYLOAD_DIR" 2>/dev/null | grep -c gfx900)
echo "gfx900 rocBLAS payloads: $n"
if [ "$n" -lt 100 ]; then
    echo "  FAIL: expected ~182. A rocBLAS update has probably replaced the directory."
    if [ -d "$BACKUP" ]; then
        echo "  restore with: sudo cp -n $BACKUP/* $PAYLOAD_DIR/"
    fi
    fail=1
fi

for dev in 0 1 2; do
    line=$(HIP_VISIBLE_DEVICES=$dev timeout 90 "$TOOLS/hip_probe" 2>&1 | tail -1)
    echo "kernel  dev$dev: $line"
    case "$line" in *PASS*) ;; *) fail=1 ;; esac
    line=$(HIP_VISIBLE_DEVICES=$dev timeout 120 "$TOOLS/hipblas_probe" 2>&1 | tail -1)
    echo "gemm    dev$dev: $line"
    case "$line" in *PASS*) ;; *) fail=1 ;; esac
done

if [ "$fail" -eq 0 ]; then
    echo "OLD-CARD ROCm: PASS — kernels and GEMMs correct on every card"
else
    echo "OLD-CARD ROCm: FAIL — see above"
fi
exit "$fail"
