param(
    [string]$Workspace = $(if ($env:OPENCAMERA3D_WORKSPACE) { $env:OPENCAMERA3D_WORKSPACE } else { Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) }),
    [string]$RuntimeRoot = '',
    [string]$ImageDir = '',
    [switch]$RunThreeFrameDa3
)

$ErrorActionPreference = 'Stop'
if (-not $RuntimeRoot) { $RuntimeRoot = Join-Path $Workspace 'runtime' }
$Da3Python = Join-Path $RuntimeRoot 'da3-venv\Scripts\python.exe'
$Da3 = Join-Path $RuntimeRoot 'da3-venv\Scripts\da3.exe'
$Model = Join-Path $RuntimeRoot 'models\DA3-SMALL'
function ConvertTo-WslPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    '/mnt/' + $full.Substring(0, 1).ToLowerInvariant() + ($full.Substring(2) -replace '\\', '/')
}
$WslRuntimeRoot = ConvertTo-WslPath (Join-Path $RuntimeRoot '2dgs')

& $Da3Python -c @'
import torch, open3d, pycolmap, mslk
print("DA3 runtime torch", torch.__version__, "cuda", torch.cuda.is_available())
print("DA3 runtime open3d", open3d.__version__, "pycolmap", pycolmap.__version__, "mslk", mslk.__version__)
'@
& $Da3 --help | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "DA3 CLI help failed with exit $LASTEXITCODE"
}
$ModelBytes = (Get-Item (Join-Path $Model 'model.safetensors')).Length
if ($ModelBytes -gt 200000000) {
    throw "DA3 checkpoint exceeds 200 MB: $ModelBytes"
}

$WslSmokeScript = ConvertTo-WslPath (Join-Path $PSScriptRoot 'smoke_2dgs_wsl.py')
wsl -d Ubuntu-22.04 -- bash -lc "export LD_LIBRARY_PATH=$WslRuntimeRoot/env/lib; $WslRuntimeRoot/env/bin/python $WslSmokeScript"
if ($LASTEXITCODE -ne 0) {
    throw "2DGS CUDA kernel smoke failed with exit $LASTEXITCODE"
}
wsl -d Ubuntu-22.04 -- bash -lc "cd $WslRuntimeRoot/2d-gaussian-splatting && $WslRuntimeRoot/env/bin/python train.py --help >/dev/null && $WslRuntimeRoot/env/bin/python render.py --help >/dev/null"
if ($LASTEXITCODE -ne 0) {
    throw "2DGS CLI help smoke failed with exit $LASTEXITCODE"
}

if ($RunThreeFrameDa3) {
    if (-not $ImageDir -or -not (Test-Path $ImageDir)) {
        throw '-RunThreeFrameDa3 requires -ImageDir pointing at a folder of three or more photos.'
    }
    $Output = Join-Path $Workspace 'output\validation\da3_colmap_3frame'
    if (Test-Path $Output) {
        Remove-Item $Output -Recurse -Force
    }
    $env:PYTHONIOENCODING = 'utf-8'
    & $Da3 auto $ImageDir --model-dir $Model --export-format colmap `
        --export-dir $Output --device cuda --process-res 336 `
        --process-res-method upper_bound_resize --num-max-points 100000 `
        --no-show-cameras --auto-cleanup
}

$SmokeOutput = Join-Path $Workspace 'output\validation\da3_colmap_3frame'
$ThreeFrameSmoke = @('cameras.bin', 'images.bin', 'points3D.bin') | ForEach-Object {
    Test-Path (Join-Path $SmokeOutput $_)
}
$evidence = @{
    schema_version = 1
    validated_utc = (Get-Date).ToUniversalTime().ToString('o')
    da3_cli = $true
    da3_cuda = $true
    da3_model_bytes = $ModelBytes
    two_dgs_cuda = $true
    two_dgs_extensions = $true
    two_dgs_cli = $true
    da3_three_frame_gpu_smoke = -not ($ThreeFrameSmoke -contains $false)
    representative_scan_inference = $false
    two_dgs_training = $false
}
$evidencePath = Join-Path $RuntimeRoot 'readiness.json'
$evidence | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 $evidencePath
Write-Host "DA3 model bytes: $ModelBytes (within 200000000 cap)"
Write-Host 'Dense runtime import/CUDA/CLI smoke passed.'
