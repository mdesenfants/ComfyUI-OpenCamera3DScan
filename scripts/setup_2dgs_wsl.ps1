param(
    [string]$Distribution = 'Ubuntu-22.04',
    # Defaults to <workspace>\runtime\2dgs (models.twodgs_runtime in opencamera_config.py).
    [string]$RuntimeRoot = (Join-Path $(if ($env:OPENCAMERA3D_WORKSPACE) { $env:OPENCAMERA3D_WORKSPACE } else { Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) }) 'runtime\2dgs'),
    [string]$RepositoryCommit = 'f3e3b9fa67bbd1c75e05167ff37391d8dab2a678',
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$BashInstaller = Join-Path $PSScriptRoot 'setup_2dgs_wsl.sh'
function ConvertTo-WslPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    '/mnt/' + $full.Substring(0, 1).ToLowerInvariant() + ($full.Substring(2) -replace '\\', '/')
}
$WslInstaller = ConvertTo-WslPath $BashInstaller
$WslRuntime = ConvertTo-WslPath $RuntimeRoot

Write-Host "WSL distribution: $Distribution"
Write-Host "Isolated 2DGS runtime: $RuntimeRoot"
Write-Host "Pinned 2DGS commit: $RepositoryCommit"
Write-Host 'Package caps: Python 3.8, PyTorch 2.0/CUDA 11.8, CUDA nvcc 11.8, Open3D 0.18.'
if (-not $Apply) {
    Write-Host 'Preview only. Re-run with -Apply to install Micromamba, solve/install the isolated CUDA environment, clone 2DGS, and build its two CUDA submodules.'
    Write-Host 'No driver, WSL, conda, or system Python package is modified.'
    exit 0
}
$distros = @((wsl -l -q) -replace '\0', '') | Where-Object { $_ }
if ($distros -notcontains $Distribution) {
    throw "WSL distribution is unavailable: $Distribution. The script does not install or enable WSL."
}
wsl -d $Distribution -- bash $WslInstaller $WslRuntime $RepositoryCommit
