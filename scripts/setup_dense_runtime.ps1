param(
    [string]$Python312 = $(if ($env:PYTHON312) { $env:PYTHON312 } else { (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object { & py -3.12 -c 'import sys; print(sys.executable)' }) }),
    # Defaults to <workspace>\runtime, matching opencamera_config.py (OPENCAMERA3D_WORKSPACE or the ComfyUI folder).
    [string]$RuntimeRoot = $(if ($env:OPENCAMERA3D_WORKSPACE) { Join-Path $env:OPENCAMERA3D_WORKSPACE 'runtime' } else { Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))) 'runtime' }),
    [string]$TorchIndexUrl = 'https://download.pytorch.org/whl/cu130',
    [string]$Da3Commit = '3d835ec1a5802d64a8b8b15f817a1ab54809bfe4',
    [switch]$Apply,
    [switch]$DownloadModel
)

$ErrorActionPreference = 'Stop'
$Venv = Join-Path $RuntimeRoot 'da3-venv'
$Python = Join-Path $Venv 'Scripts\python.exe'
$Pip = Join-Path $Venv 'Scripts\pip.exe'
$Da3Source = Join-Path $RuntimeRoot 'Depth-Anything-3'
$ModelDir = Join-Path $RuntimeRoot 'models\DA3-SMALL'

Write-Host "Python 3.12: $Python312"
Write-Host "Isolated runtime: $Venv"
Write-Host "DA3 source commit: $Da3Commit"
Write-Host "Bounded model download: DA3-SMALL (~131 MiB, only with -DownloadModel)"
if (-not $Apply) {
    Write-Host 'Preview only. Re-run with -Apply to create the isolated runtime; add -DownloadModel for the ~131 MiB checkpoint.'
    exit 0
}
if (-not (Test-Path $Python312)) {
    throw "Python 3.12 is required for DA3's NumPy<2 stack: $Python312"
}
New-Item -ItemType Directory -Force $RuntimeRoot | Out-Null
if (-not (Test-Path $Python)) {
    & $Python312 -m venv $Venv
}
& $Python -m pip install --upgrade pip
& $Python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url $TorchIndexUrl
& $Python -m pip install -U mslk --index-url $TorchIndexUrl
& $Python -m pip install -r (Join-Path (Split-Path -Parent $PSScriptRoot) 'requirements\da3-runtime.txt')
if (-not (Test-Path (Join-Path $Da3Source '.git'))) {
    git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git $Da3Source
}
git -C $Da3Source checkout --detach $Da3Commit
& $Pip install -e $Da3Source
& $Python -c "import torch,open3d,depth_anything_3; print('dense runtime imports OK'); print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'open3d',open3d.__version__)"

if ($DownloadModel) {
    $Api = Invoke-RestMethod 'https://huggingface.co/api/models/depth-anything/DA3-SMALL/tree/main?recursive=false&expand=false'
    $Needed = $Api | Where-Object { $_.path -in @('config.json', 'model.safetensors') }
    $Bytes = ($Needed | Measure-Object -Property size -Sum).Sum
    if ($Bytes -le 0 -or $Bytes -gt 200000000) {
        throw "Refusing model download outside the 200 MB bound; API reported $Bytes bytes."
    }
    New-Item -ItemType Directory -Force $ModelDir | Out-Null
    & (Join-Path $Venv 'Scripts\hf.exe') download depth-anything/DA3-SMALL `
        config.json model.safetensors --local-dir $ModelDir
    $Actual = (Get-ChildItem $ModelDir -File | Measure-Object -Property Length -Sum).Sum
    if ($Actual -gt 200000000) {
        throw "Downloaded model files exceed 200 MB: $Actual"
    }
}

Write-Host "Dense CLI: $(Join-Path $Venv 'Scripts\da3.exe')"
Write-Host "Local model directory: $ModelDir (populated only with -DownloadModel)"
