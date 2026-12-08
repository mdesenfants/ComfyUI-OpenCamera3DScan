#!/usr/bin/env bash
set -euo pipefail

runtime_root="${1:?runtime root required}"
repo_commit="${2:?2DGS commit required}"
repo_dir="${runtime_root}/2d-gaussian-splatting"
micromamba="${runtime_root}/bin/micromamba"
environment="${runtime_root}/env"

mkdir -p "${runtime_root}/bin"
if [[ ! -x "${micromamba}" ]]; then
  tmp="$(mktemp -d)"
  trap 'rm -rf "${tmp}"' EXIT
  curl -fL https://micro.mamba.pm/api/micromamba/linux-64/latest -o "${tmp}/micromamba.tar.bz2"
  tar -xjf "${tmp}/micromamba.tar.bz2" -C "${tmp}"
  install -m 755 "${tmp}/bin/micromamba" "${micromamba}"
fi

export MAMBA_ROOT_PREFIX="${runtime_root}/mamba-root"
if [[ ! -x "${environment}/bin/python" ]]; then
  "${micromamba}" create -y -p "${environment}" \
    -c pytorch -c nvidia -c conda-forge \
    python=3.8.18 pytorch=2.0.0 torchvision=0.15.0 pytorch-cuda=11.8 \
    cuda-nvcc=11.8 cuda-cudart-dev=11.8 cuda-cccl=11.8 'mkl<2024'
fi

if [[ ! -d "${repo_dir}/.git" ]]; then
  git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git "${repo_dir}"
fi
git -C "${repo_dir}" checkout --detach "${repo_commit}"
git -C "${repo_dir}" submodule update --init --recursive

export CUDA_HOME="${environment}"
export PATH="${environment}/bin:${PATH}"
export LD_LIBRARY_PATH="${environment}/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
"${environment}/bin/python" -m pip install \
  'open3d==0.18.0' 'mediapy==1.1.2' 'lpips==0.1.4' \
  'scikit-image==0.21.0' 'tqdm==4.66.2' 'trimesh==4.3.2' \
  plyfile opencv-python
"${environment}/bin/python" -m pip install \
  "${repo_dir}/submodules/diff-surfel-rasterization" \
  "${repo_dir}/submodules/simple-knn"

"${environment}/bin/python" - <<'PY'
import torch
import diff_surfel_rasterization
import simple_knn
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("2DGS rasterizer import OK")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not visible to the isolated 2DGS runtime")
PY

cat > "${runtime_root}/installation.json" <<JSON
{
  "repository_commit": "${repo_commit}",
  "python": "3.8.18",
  "pytorch": "2.0.0",
  "cuda": "11.8",
  "open3d": "0.18.0"
}
JSON
echo "2DGS runtime ready: ${environment}/bin/python"
