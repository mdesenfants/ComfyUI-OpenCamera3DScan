param(
    [string]$Python312 = $(if ($env:PYTHON312) { $env:PYTHON312 } else { (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object { & py -3.12 -c 'import sys; print(sys.executable)' }) }),
    # Defaults to <workspace>\runtime, matching opencamera_config.py (OPENCAMERA3D_WORKSPACE or the ComfyUI folder).
    [string]$RuntimeRoot = $(if ($env:OPENCAMERA3D_WORKSPACE) { Join-Path $env:OPENCAMERA3D_WORKSPACE 'runtime' } else { Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))) 'runtime' }),
    [ValidateSet('isolation', 'mitsuba')]
    [string[]]$Runtime = @('isolation', 'mitsuba'),
    [switch]$Apply,
    [switch]$DownloadModels
)

# Creates the CPU ONNX "isolation" venv (generic foreground masks) and the Mitsuba 3 venv (posterior fit) from the
# pinned files in requirements\. -DownloadModels fetches the two ONNX models the generic mask observer accepts and
# verifies the SHA-256 that orbit_generic_masks.py / orbit_frames.py require. The dense (DA3) runtime has its own
# script: setup_dense_runtime.ps1.
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot
$Models = Join-Path $RuntimeRoot 'models'
$Onnx = @(
    @{ Name = 'palm_detection_mediapipe_2023feb.onnx'; Bytes = 3905734
       Sha256 = '78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c'
       Url = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx'
       Licence = 'Apache-2.0 (OpenCV Zoo)' },
    @{ Name = 'birefnet-general.onnx'; Bytes = 972666916
       Sha256 = '58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c'
       Url = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx'
       Licence = 'no licence stated on this ONNX asset; upstream BiRefNet is MIT (see LICENSES.md)' }
)

Write-Host "Python 3.12: $Python312"
Write-Host "Runtime root: $RuntimeRoot"
foreach ($name in $Runtime) {
    Write-Host ("  {0}-venv <- requirements\{0}-runtime.txt" -f $name)
}
if ($DownloadModels) {
    foreach ($m in $Onnx) { Write-Host ("  models\{0} ({1:N0} bytes; {2})" -f $m.Name, $m.Bytes, $m.Licence) }
}
if (-not $Apply) {
    Write-Host 'Preview only. Re-run with -Apply to create the environments (and -DownloadModels for the ONNX models).'
    exit 0
}
if (-not $Python312 -or -not (Test-Path $Python312)) {
    throw "Python 3.12 is required: '$Python312'. Pass -Python312 <path to python.exe>."
}
New-Item -ItemType Directory -Force $RuntimeRoot | Out-Null
foreach ($name in $Runtime) {
    $venv = Join-Path $RuntimeRoot "$name-venv"
    $python = Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $python)) { & $Python312 -m venv $venv }
    & $python -m pip install --upgrade pip
    & $python -m pip install -r (Join-Path $Repo "requirements\$name-runtime.txt")
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for $name" }
    $probe = if ($name -eq 'isolation') { 'import onnxruntime, cv2, numpy; print(onnxruntime.__version__)' }
             else { 'import mitsuba, drjit; print(mitsuba.__version__)' }
    & $python -c $probe
}
if ($DownloadModels) {
    New-Item -ItemType Directory -Force $Models | Out-Null
    foreach ($m in $Onnx) {
        $dest = Join-Path $Models $m.Name
        if (-not (Test-Path $dest) -or (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower() -ne $m.Sha256) {
            $part = "$dest.part"
            Invoke-WebRequest -Uri $m.Url -OutFile $part -UseBasicParsing
            $got = (Get-FileHash $part -Algorithm SHA256).Hash.ToLower()
            if ($got -ne $m.Sha256) {
                Remove-Item $part
                throw "SHA-256 mismatch for $($m.Name): got $got, expected $($m.Sha256)"
            }
            Move-Item -Force $part $dest
        }
        Write-Host "verified $dest"
    }
}
Write-Host 'Done. Run: <ComfyUI python> custom_nodes\ComfyUI-OpenCamera3DScan\opencamera_config.py --check'
