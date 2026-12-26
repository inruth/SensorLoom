<#
The release bundle on a Windows without anything: no Visual C++ runtime, no Python, no developer tools, a
user name with a space and an accent. GitHub's Windows has all of those, so what is missing shows only here.
Starts a Windows container (the same Windows as the machine), sets the bundle up in it for the CPU and
trains a little. For CI, on windows-2022.

  test-clean-windows.ps1 -Zip BUNDLE.zip -Photos data\in\sample-tree
#>
param([string]$Zip, [string]$Photos, [switch]$Inside)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if (-not $Inside) {
  $share = Join-Path $env:RUNNER_TEMP 'clean'
  New-Item -ItemType Directory -Force "$share\spare" | Out-Null
  Copy-Item $Zip "$share\bundle.zip"
  Copy-Item -Recurse $Photos "$share\photos"
  Copy-Item $PSCommandPath, (Join-Path $PSScriptRoot 'dll_imports.py') $share
  # Windows' own DLLs, for those a Windows without a desktop lacks (dll_imports.py)
  Get-ChildItem "$env:SystemRoot\System32\*" -File -Include *.dll, *.drv | Where-Object { $_.Length -lt 30MB } | Copy-Item -Destination "$share\spare" -ErrorAction SilentlyContinue
  $image = 'mcr.microsoft.com/windows/servercore:ltsc2022'
  & docker pull -q $image
  if ($LASTEXITCODE -ne 0) { throw 'FAILED: docker pull' }
  & docker run --rm --isolation=process -v "${share}:C:\share" $image powershell -NoProfile -ExecutionPolicy Bypass -File C:\share\test-clean-windows.ps1 -Inside
  exit $LASTEXITCODE
}

# ---- in the container
trap { Write-Host "error: $_"; exit 1 }
function Check($ok, $what) { if ($ok) { Write-Host "ok   $what" } else { throw "FAILED: $what" } }
function Step($t) { Write-Host "`n#### $t ($([int]((Get-Date) - $start).TotalSeconds) s)" }
$start = Get-Date
$sys = "$env:SystemRoot\System32"
foreach ($f in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') { Check (-not (Test-Path "$sys\$f")) "this Windows has no $f" }

$user = 'C:\Users\Zo' + [char]0xEB + ' Test'
$env:USERPROFILE = $user
$env:LOCALAPPDATA = "$user\AppData\Local"; $env:APPDATA = "$user\AppData\Roaming"
$env:TEMP = "$user\AppData\Local\Temp"; $env:TMP = $env:TEMP
$env:UV_PYTHON_INSTALL_DIR = "$env:APPDATA\uv\python"; $env:UV_CACHE_DIR = "$env:LOCALAPPDATA\uv\cache"   # uv asks Windows, not these variables
New-Item -ItemType Directory -Force $env:TEMP, $env:APPDATA | Out-Null
$dir = 'C:\sensor loom'

Step 'Install'
Expand-Archive C:\share\bundle.zip C:\x
Move-Item (Get-ChildItem C:\x -Directory | Select-Object -First 1).FullName $dir
Set-Location $dir
$loom = "$dir\bin\loom.cmd"
& $loom list | Out-Null
Check ($LASTEXITCODE -eq 0) 'bin\loom starts'

Step 'setup.ps1 -Cpu -Rig'
& powershell -NoProfile -ExecutionPolicy Bypass -File "$dir\setup.ps1" -Cpu -Rig
Check ($LASTEXITCODE -eq 0) 'setup.ps1 finishes'
$venv = "$user\venvs\3dgs"; $rig = "$user\venvs\rig"; $tools = "$env:LOCALAPPDATA\sensorloom\tools"
$py = "$venv\Scripts\python.exe"
Check ((Get-AuthenticodeSignature "$venv\Scripts\msvcp140.dll").SignerCertificate.Subject -match 'O=Microsoft Corporation') 'msvcp140.dll is signed by Microsoft'

Step 'DLLs'
& $py C:\share\dll_imports.py C:\share\spare "$dir\bin" "$tools\colmap\bin" $venv $rig
Check ($LASTEXITCODE -eq 0) 'every program finds its DLLs'
& $py -c 'import torch, torchvision, cv2, pycolmap, scipy, plyfile'
Check ($LASTEXITCODE -eq 0) 'PyTorch, OpenCV and pycolmap load'
& "$rig\Scripts\python.exe" -c 'import kiss_icp, rko_lio, rosbags, av, cv2'
Check ($LASTEXITCODE -eq 0) 'the packages for sensor rigs load'
$out = & "$tools\colmap\bin\colmap.exe" help
Check ($LASTEXITCODE -eq 0) 'COLMAP starts'
$out = & "$tools\ffmpeg\ffmpeg.exe" -version
Check ($LASTEXITCODE -eq 0) 'ffmpeg starts'

Step 'Steps are ready'
$json = (& $loom doctor --json) -join "`n"
$mods = ($json | ConvertFrom-Json).modules
foreach ($m in 'trainers.gsplat', 'sfm.colmap', 'ingest.video', 'eval.masked_metrics', 'fusion.rig') { Check $mods.$m.ok "$m ($($mods.$m.missing -join '; '))" }

Step 'Train'
function Train($photos, $name) {
  & $loom pipeline pipelines/colmap_to_splat.toml --input "dataset=$photos" --name $name --enable split --enable render --enable eval --set train.iterations=30 --set train.max_width=320 | Out-Host
  $LASTEXITCODE -eq 0 -and (Test-Path "$dir\data\out\$name\train\splat.ply")
}
Copy-Item -Recurse C:\share\photos "$dir\data\in\photos"
Check (Train "$dir\data\in\photos" 'clean') 'trains, renders and scores'
Copy-Item -Recurse C:\share\photos "$user\photos"
Check (Train "$user\photos" 'accent') 'trains with photos in a folder with an accent'
New-Item -ItemType Directory -Force "$user\few\images" | Out-Null
Get-ChildItem "$user\photos\images" | Select-Object -First 12 | Copy-Item -Destination "$user\few\images"
& $loom run sfm.colmap --in "images=$user\few" --out "$user\sfm" | Out-Host
if ((Test-Path "$user\sfm\work\database.db") -and (Get-Content "$user\sfm\main.log" -Raw) -match 'Processed file \[12/12\]') { Write-Host 'ok   COLMAP reads photos in a folder with an accent' } else { Write-Host '::warning::COLMAP does not read photos in a folder with an accent in its name' }
Step 'All checks passed'
exit 0
