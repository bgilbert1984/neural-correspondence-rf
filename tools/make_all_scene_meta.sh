#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./tools/make_all_scene_meta.sh /path/to/real_dataset
#
# Environment overrides (optional):
#   FOCAL_LENGTH  - focal length in pixels (default: 800.0)
#   CAM_MODE      - either "static" or "circle" (default: static)
#   CAM_POS       - for cam-mode=static, "x,y,z" (default: 0,0,0)
#   RADIUS        - for cam-mode=circle, orbit radius (default: 2.0)
#   CAM_HEIGHT    - for cam-mode=circle, camera Y (default: 0.0)
#   TARGET        - look-at target "x,y,z" (default: 0,0,0)
#   UP            - up vector "x,y,z" (default: 0,1,0)
#   TIME_MODE     - "normalized" or "seconds" (default: normalized)
#   FPS           - fps if TIME_MODE=seconds (default: 30.0)

DATA_ROOT="${1:-}"
if [[ -z "${DATA_ROOT}" ]]; then
  echo "Usage: $0 /path/to/real_dataset"
  exit 1
fi

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "ERROR: DATA_ROOT '${DATA_ROOT}' is not a directory."
  exit 1
fi

# Defaults (can be overridden via env)
FOCAL_LENGTH="${FOCAL_LENGTH:-800.0}"
CAM_MODE="${CAM_MODE:-static}"
CAM_POS="${CAM_POS:-0,0,0}"
RADIUS="${RADIUS:-2.0}"
CAM_HEIGHT="${CAM_HEIGHT:-0.0}"
TARGET="${TARGET:-0,0,0}"
UP="${UP:-0,1,0}"
TIME_MODE="${TIME_MODE:-normalized}"
FPS="${FPS:-30.0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAKE_META="${SCRIPT_DIR}/make_scene_meta.py"

if [[ ! -f "${MAKE_META}" ]]; then
  echo "ERROR: make_scene_meta.py not found at ${MAKE_META}"
  exit 1
fi

echo "[make_all_scene_meta] DATA_ROOT=${DATA_ROOT}"
echo "[make_all_scene_meta] Using FOCAL_LENGTH=${FOCAL_LENGTH}, CAM_MODE=${CAM_MODE}, TIME_MODE=${TIME_MODE}"

for scene_dir in "${DATA_ROOT}"/*; do
  if [[ ! -d "${scene_dir}" ]]; then
    continue
  fi
  if [[ ! -d "${scene_dir}/images" ]]; then
    continue
  fi

  scene_name="$(basename "${scene_dir}")"
  meta_path="${scene_dir}/scene_meta.json"

  echo "[make_all_scene_meta] Processing scene: ${scene_name}"

  if [[ -f "${meta_path}" ]]; then
    echo "  -> scene_meta.json already exists, skipping (delete if you want to regenerate)."
    continue
  fi

  args=(
    --scene-dir "${scene_dir}"
    --scene-id  "${scene_name}"
    --focal-length "${FOCAL_LENGTH}"
    --cam-mode "${CAM_MODE}"
    --time-mode "${TIME_MODE}"
    --fps "${FPS}"
    --up "${UP}"
  )

  if [[ "${CAM_MODE}" == "static" ]]; then
    args+=( --cam-pos "${CAM_POS}" )
  else
    args+=( --radius "${RADIUS}" --cam-height "${CAM_HEIGHT}" --target "${TARGET}" )
  fi

  echo "  -> python3 ${MAKE_META} ${args[*]}"
  python3 "${MAKE_META}" "${args[@]}"
done

echo "[make_all_scene_meta] Done."
