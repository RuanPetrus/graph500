#!/usr/bin/env bash
set -euo pipefail

SCALE="${1:-10}"
EDGEFACTOR="${2:-16}"
NP="${3:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REF_FILE="$(mktemp /tmp/graph500_ref_edges.XXXXXX)"
NVSHMEM_FILE="$(mktemp /tmp/graph500_nvshmem_edges.XXXXXX)"

cleanup() {
  rm -f "$REF_FILE" "$NVSHMEM_FILE"
}
trap cleanup EXIT

make -C "$ROOT_DIR/src" graph500_reference_bfs graph500_nvshmem_custom_bfs

REUSEFILE=1 TMPFILE="$REF_FILE" \
mpirun --allow-run-as-root --use-hwthread-cpus -np "$NP" \
  "$ROOT_DIR/src/graph500_reference_bfs" "$SCALE" "$EDGEFACTOR"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
NVSHMEM_BOOTSTRAP="${NVSHMEM_BOOTSTRAP:-mpi}" \
REUSEFILE=1 TMPFILE="$NVSHMEM_FILE" \
mpirun --allow-run-as-root -np "$NP" \
  "$ROOT_DIR/src/graph500_nvshmem_custom_bfs" "$SCALE" "$EDGEFACTOR"

if cmp -s "$REF_FILE" "$NVSHMEM_FILE"; then
  printf 'Graph generation outputs match for SCALE=%s EDGEFACTOR=%s NP=%s\n' "$SCALE" "$EDGEFACTOR" "$NP"
else
  printf 'Graph generation outputs differ for SCALE=%s EDGEFACTOR=%s NP=%s\n' "$SCALE" "$EDGEFACTOR" "$NP" >&2
  cmp "$REF_FILE" "$NVSHMEM_FILE" >&2
  exit 1
fi
