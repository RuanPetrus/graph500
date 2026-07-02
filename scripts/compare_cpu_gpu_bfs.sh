#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/results/cpu_gpu_bfs_$(date +%Y%m%d_%H%M%S)}"

MIN_SCALE="${MIN_SCALE:-12}"
MAX_SCALE="${MAX_SCALE:-22}"
EDGEFACTOR="${EDGEFACTOR:-16}"
CPU_NP="${CPU_NP:-1}"
GPU_NP="${GPU_NP:-1}"

CPU_BIN="${CPU_BIN:-$ROOT_DIR/src/graph500_reference_bfs}"
GPU_BIN="${GPU_BIN:-$ROOT_DIR/src/graph500_nvshmem_custom_bfs}"

CPU_MPIRUN="${CPU_MPIRUN:-mpirun --allow-run-as-root --use-hwthread-cpus --bind-to hwthread}"
GPU_MPIRUN="${GPU_MPIRUN:-mpirun --allow-run-as-root}"

RUN_VALIDATION="${RUN_VALIDATION:-0}"
MAKE_TARGETS="${MAKE_TARGETS:-graph500_reference_bfs graph500_nvshmem_custom_bfs}"

usage() {
  printf 'Usage: %s [MIN_SCALE] [MAX_SCALE] [EDGEFACTOR]\n' "$0"
  printf '\nEnvironment overrides:\n'
  printf '  CPU_NP=%s GPU_NP=%s OUT_DIR=%s\n' "$CPU_NP" "$GPU_NP" "$OUT_DIR"
  printf '  RUN_VALIDATION=1 keeps Graph500 validation enabled. Default uses SKIP_VALIDATION=1 for benchmarks.\n'
  printf '  CPU_MPIRUN and GPU_MPIRUN can override mpirun flags.\n'
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -ge 1 ]]; then MIN_SCALE="$1"; fi
if [[ $# -ge 2 ]]; then MAX_SCALE="$2"; fi
if [[ $# -ge 3 ]]; then EDGEFACTOR="$3"; fi

mkdir -p "$OUT_DIR/logs"

CSV="$OUT_DIR/teps_by_scale.csv"
SUMMARY="$OUT_DIR/summary.txt"

printf 'implementation,scale,edgefactor,np,median_teps,status,log\n' > "$CSV"

make -C "$ROOT_DIR/src" $MAKE_TARGETS

run_one() {
  local impl="$1"
  local scale="$2"
  local np="$3"
  local bin="$4"
  local mpirun_cmd="$5"
  local log="$OUT_DIR/logs/${impl}_scale_${scale}.log"
  local status="ok"
  local teps=""

  if [[ "$impl" == "gpu" ]]; then
    if [[ "$RUN_VALIDATION" == "1" ]]; then
      env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NVSHMEM_BOOTSTRAP="${NVSHMEM_BOOTSTRAP:-mpi}" \
        $mpirun_cmd -np "$np" "$bin" "$scale" "$EDGEFACTOR" >"$log" 2>&1 || status="failed"
    else
      env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NVSHMEM_BOOTSTRAP="${NVSHMEM_BOOTSTRAP:-mpi}" SKIP_VALIDATION=1 \
        $mpirun_cmd -np "$np" "$bin" "$scale" "$EDGEFACTOR" >"$log" 2>&1 || status="failed"
    fi
  else
    if [[ "$RUN_VALIDATION" == "1" ]]; then
      $mpirun_cmd -np "$np" "$bin" "$scale" "$EDGEFACTOR" >"$log" 2>&1 || status="failed"
    else
      env SKIP_VALIDATION=1 $mpirun_cmd -np "$np" "$bin" "$scale" "$EDGEFACTOR" >"$log" 2>&1 || status="failed"
    fi
  fi

  if [[ "$status" == "ok" ]]; then
    teps="$(awk -F: '/bfs  median_TEPS/ {gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}' "$log")"
    if [[ -z "$teps" ]] || grep -q 'No results printed for invalid run' "$log"; then
      status="invalid"
    fi
  fi

  printf '%s,%s,%s,%s,%s,%s,%s\n' "$impl" "$scale" "$EDGEFACTOR" "$np" "$teps" "$status" "$log" >> "$CSV"
  [[ "$status" == "ok" ]]
}

max_common=""
stop_reason=""

for ((scale = MIN_SCALE; scale <= MAX_SCALE; scale++)); do
  printf 'Running SCALE=%s edgefactor=%s\n' "$scale" "$EDGEFACTOR"

  cpu_ok=0
  gpu_ok=0

  if run_one cpu "$scale" "$CPU_NP" "$CPU_BIN" "$CPU_MPIRUN"; then
    cpu_ok=1
  fi

  if run_one gpu "$scale" "$GPU_NP" "$GPU_BIN" "$GPU_MPIRUN"; then
    gpu_ok=1
  fi

  if [[ "$cpu_ok" == "1" && "$gpu_ok" == "1" ]]; then
    max_common="$scale"
  else
    stop_reason="Stopped at SCALE=$scale because cpu_ok=$cpu_ok gpu_ok=$gpu_ok"
    break
  fi
done

{
  printf 'Output directory: %s\n' "$OUT_DIR"
  printf 'CSV: %s\n' "$CSV"
  printf 'MIN_SCALE: %s\nMAX_SCALE: %s\nEDGEFACTOR: %s\n' "$MIN_SCALE" "$MAX_SCALE" "$EDGEFACTOR"
  printf 'CPU_NP: %s\nGPU_NP: %s\n' "$CPU_NP" "$GPU_NP"
  printf 'RUN_VALIDATION: %s\n' "$RUN_VALIDATION"
  if [[ -n "$max_common" ]]; then
    printf 'Max common successful SCALE: %s\n' "$max_common"
  else
    printf 'Max common successful SCALE: none\n'
  fi
  if [[ -n "$stop_reason" ]]; then
    printf '%s\n' "$stop_reason"
  fi
} | tee "$SUMMARY"

if command -v python3 >/dev/null 2>&1; then
  python3 "$ROOT_DIR/scripts/plot_teps_by_scale.py" "$CSV" "$OUT_DIR/teps_by_scale.png" || \
    printf 'Plot generation failed. CSV is still available at %s\n' "$CSV" >&2
fi
