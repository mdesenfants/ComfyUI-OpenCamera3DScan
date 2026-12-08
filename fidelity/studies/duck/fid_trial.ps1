param([Parameter(Mandatory)][string]$Recipe, [Parameter(Mandatory)][string]$Fold, [string]$Tag = "", [string]$Device = "cpu",
      [Parameter(Mandatory)][string]$Python, [string[]]$Extra = @())
# HISTORICAL DUCK STUDY ONLY: reproduces the duck recipe screening; not part of the generic lane.
# Needs FID_CAPTURE_MANIFEST (a duck manifest from duck_manifest.py, whose NEW work_dir receives the outputs) and
# OPENCAMERA3D_DUCK_WORKSPACE. -Python is the interpreter with torch/open3d (python.da3 in opencamera_config).
# Runs one fit + a no-photo stride-4 screen score on the fold; both are train-only fits, scored on the fold's held-out frames.
$ErrorActionPreference = "Stop"
if (-not $env:FID_CAPTURE_MANIFEST) { throw "set FID_CAPTURE_MANIFEST to a duck manifest (studies/duck/duck_manifest.py)" }
if (-not $env:OPENCAMERA3D_DUCK_WORKSPACE) { throw "set OPENCAMERA3D_DUCK_WORKSPACE (historical duck study only)" }
$scripts = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$fid = (& $Python -c "import sys; sys.path.insert(0, r'$scripts'); import fid_common; print(fid_common.FID)").Trim()
$name = if ($Tag) { "$Recipe-$Tag" } else { $Recipe }
$out = "$fid\candidates\$name\$Fold"
New-Item -ItemType Directory -Force $out | Out-Null
New-Item -ItemType Directory -Force "$fid\benchmark\scores" | Out-Null
Set-Location $scripts
& $Python -W ignore fid_fit.py --fold $Fold --recipe $Recipe --out $out --device $Device @Extra *> "$out\fit.log.txt"
& $Python -W ignore fid_bench.py --mesh "$fid\candidates\$name\{fold}\mesh.ply" --name "scr_$name" --folds $Fold --stride 4 --no-photo --out "$fid\benchmark\scores\scr_${name}_$Fold.json" *> "$out\score.log.txt"
"done $name $Fold" | Out-File "$out\done.txt"