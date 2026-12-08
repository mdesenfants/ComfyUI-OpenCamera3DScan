#!/usr/bin/env bash
set -euo pipefail

runtime_root="${1:?isolated 2DGS runtime root}"
repository="${2:?2DGS repository root}"
dataset="${3:?2DGS COLMAP dataset}"
model_output="${4:?2DGS model output}"
mode="${5:-train}"
iterations="${6:-10000}"
resolution="${7:-2}"
mesh_resolution="${8:-768}"

export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="${runtime_root}/env/lib:${LD_LIBRARY_PATH:-}"
python="${runtime_root}/env/bin/python"

if [[ "${mode}" == "train" ]]; then
  "${python}" "${repository}/train.py" \
    -s "${dataset}" -m "${model_output}" -r "${resolution}" \
    --iterations "${iterations}" --depth_ratio 0 \
    --lambda_normal 0.05 --lambda_dist 0.0 --port 60123
elif [[ "${mode}" == "render" ]]; then
  "${python}" "${repository}/render.py" \
    -s "${dataset}" -m "${model_output}" -r "${resolution}" \
    --skip_train --skip_test --mesh_res "${mesh_resolution}" \
    --depth_ratio 0 --unbounded
else
  echo "Unknown mode: ${mode}" >&2
  exit 2
fi
