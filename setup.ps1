<#
Sets up Sensorloom on Windows: the Python environments the modules run in, COLMAP and ffmpeg, then
checks the machine (bin\loom doctor). Nothing needs administrator rights.

  powershell -ExecutionPolicy Bypass -File setup.ps1          NVIDIA GPU if there is one, else CPU
  ... setup.ps1 -Cpu                                          CPU only, also with a GPU
  ... setup.ps1 -Rig                                          also sensor rigs from a rig file (LiDAR, cameras, IMU)

  ... setup.ps1 -SelfContained                                everything inside this folder (venvs\, tools\):
                                                              Python, PyTorch, COLMAP, caches. What the
                                                              .exe installer uses, so removing it leaves nothing

Options: -Venvs DIR (default %USERPROFILE%\venvs), -Tools DIR (default %LOCALAPPDATA%\sensorloom\tools)
Safe to rerun: what is there already is kept. Paths it chose are written to config\local.toml
(created if missing, never overwritten). Inria 3DGS, NVIDIA 3DGUT and ROS steps are Linux only.
#>
param([switch]$Cpu, [switch]$Rig, [switch]$SelfContained, [switch]$Pause, [string]$Venvs = (Join-Path $env:USERPROFILE 'venvs'), [string]$Tools = (Join-Path $env:LOCALAPPDATA 'sensorloom\tools'))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with its bar
$Root = $PSScriptRoot

# Same versions as setup.sh
$Torch = 'torch==2.14.1', 'torchvision==0.29.1'
$Gsplat = '1.5.3'
$Packages = 'torchmetrics==1.8.2', 'pycolmap', 'numpy', 'scipy', 'opencv-python', 'pillow', 'plyfile', 'tqdm', 'joblib', 'ninja', 'setuptools', 'wheel', 'imageio-ffmpeg'
$RigPackages = 'rosbags==0.11.11', 'rko-lio==0.4.3', 'kiss-icp==1.3.0', 'av==19.1.0', 'numpy', 'scipy', 'opencv-python-headless', 'pillow'
$Colmap = '4.2.1'
$ColmapSha = @{
  cuda   = 'e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881'
  nocuda = 'c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae'
}

# rerun in a folder the .exe installer made (as the Setup tab suggests): keep everything inside it
$before = Join-Path $Root 'config\setup-options'
if (-not $PSBoundParameters.ContainsKey('Venvs') -and -not $PSBoundParameters.ContainsKey('Tools') -and (Test-Path $before) -and ((Get-Content $before -Raw) -match '-SelfContained')) { $SelfContained = $true }

if ($SelfContained) {
  $Venvs = Join-Path $Root 'venvs'
  $Tools = Join-Path $Root 'tools'
  # uv, the Python it downloads and its cache; downloaded model weights
  $env:UV_UNMANAGED_INSTALL = Join-Path $Tools 'uv'
  $env:UV_PYTHON_INSTALL_DIR = Join-Path $Tools 'python'
  $env:UV_PYTHON_PREFERENCE = 'only-managed'
  $env:UV_PYTHON_INSTALL_BIN = '0'
  $env:UV_PYTHON_INSTALL_REGISTRY = '0'
  $env:UV_CACHE_DIR = Join-Path $Tools 'uv-cache'
  $env:PATH = "$env:UV_UNMANAGED_INSTALL;$env:PATH"
}

# the installer's window would close before a message can be read
function Leave($code) { if ($Pause -and $code -ne 0) { Read-Host "`nPress Enter to close" | Out-Null }; exit $code }
trap { Write-Host "`nsetup: $_" -ForegroundColor Red; Leave 1 }

function Step($t) { Write-Host "`n== $t" }
function Fail($t) { Write-Host "`nsetup: $t" -ForegroundColor Red; Leave 1 }
function Run($exe) {
  & $exe @args
  if ($LASTEXITCODE -ne 0) { Fail "$exe $args failed (exit $LASTEXITCODE)" }
}
function WriteText($path, $text) { [IO.File]::WriteAllText($path, $text) }   # UTF-8 without a byte order mark
function Slash($p) { $p.Replace('\', '/') }

# remembered, so updates (scripts\install.ps1) set up the same environments again
New-Item -ItemType Directory -Force (Join-Path $Root 'config') | Out-Null
$opts = @(); if ($Cpu) { $opts += '-Cpu' }; if ($Rig) { $opts += '-Rig' }; if ($SelfContained) { $opts += '-SelfContained' }
WriteText (Join-Path $Root 'config\setup-options') ($opts -join ' ')

Step 'Checking the basics'
$gpu = ''; $oldGpu = $false
if (-not $Cpu) {
  if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { $gpu = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | Select-Object -First 1) }
  $cap = [version]'0.0'
  if ($gpu -and [version]::TryParse(($gpu -split ',')[-1].Trim(), [ref]$cap) -and $cap -lt [version]'7.5') {
    Write-Host "$gpu is too old for CUDA 13 (it needs a GTX 16 / RTX 20 series card or newer): setting up for the CPU."
    $Cpu = $true; $oldGpu = $true
  } elseif ($gpu) {
    Write-Host "GPU: $gpu"
    $driver = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1)
    if ($driver -match '^\s*(\d+)\.' -and [int]$Matches[1] -lt 580) { Write-Host "note: NVIDIA driver $driver is too old for CUDA 13: training needs 580 or newer. Update it, then restart the computer." }
  } else { Write-Host 'No NVIDIA GPU found (nvidia-smi): setting up for the CPU.'; $Cpu = $true }
}
if ($SelfContained) {
  # its own uv, also when this user has one: the same on every machine
  if (-not (Test-Path (Join-Path $env:UV_UNMANAGED_INSTALL 'uv.exe'))) {
    Step 'Getting uv (the Python package manager)'
    Run powershell -NoProfile -ExecutionPolicy Bypass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
  }
} elseif (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  $env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Step 'Installing uv (the Python package manager) for this user'
    Run powershell -NoProfile -ExecutionPolicy Bypass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
  }
}

$gs = Join-Path $Venvs '3dgs'
$py = Join-Path $gs 'Scripts\python.exe'
Step "gs environment: $gs"
if (-not (Test-Path $py)) { Run uv venv --python 3.12 $gs }
$index = if ($Cpu) { 'cpu' } else { 'cu130' }
# with its build (+cpu, +cu130): else the other one counts as installed, e.g. after a GPU was added
$Torch = $Torch | ForEach-Object { "$_+$index" }
Run uv pip install --python $py @Torch --index-url "https://download.pytorch.org/whl/$index"
Run uv pip install --python $py @Packages
if ($Cpu) {
  Run uv pip install --python $py "gsplat==$Gsplat"
} else {
  # gsplat has GPU code that must be compiled for this torch: releases bring it compiled in wheels\
  & $py -c "import glob, os, sys, sysconfig; sys.exit(not glob.glob(os.path.join(sysconfig.get_path('platlib'), 'gsplat', 'csrc*.pyd')))"
  if ($LASTEXITCODE -ne 0) {
    $wheel = Get-ChildItem (Join-Path $Root 'wheels') -Filter 'gsplat-*win_amd64.whl' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($wheel) {
      Run uv pip install --python $py --reinstall-package gsplat $wheel.FullName
    } else {
      Step 'Compiling gsplat (needs Visual Studio Build Tools with C++ and the CUDA 13 toolkit; some minutes)'
      if (-not $env:CUDA_PATH) { Fail 'CUDA toolkit not found (CUDA_PATH). Install CUDA 13 from NVIDIA, use a Sensorloom release (it brings gsplat compiled), or run setup.ps1 -Cpu.' }
      $env:TORCH_CUDA_ARCH_LIST = ($gpu -split ',')[-1].Trim()
      $tmp = Join-Path ([IO.Path]::GetTempPath()) ('gsplat-' + [Guid]::NewGuid().ToString('N'))
      Run $py (Join-Path $Root 'scripts\gsplat_source.py') $tmp
      Run uv pip install --python $py --reinstall-package gsplat --no-build-isolation (Join-Path $tmp "gsplat-$Gsplat")
      Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    }
  }
}

if ($Rig) {
  $rigPy = Join-Path $Venvs 'rig\Scripts\python.exe'
  Step "rig environment: $(Join-Path $Venvs 'rig') (rosbags, rko-lio, KISS-ICP)"
  if (-not (Test-Path $rigPy)) { Run uv venv --python 3.12 (Join-Path $Venvs 'rig') }
  Run uv pip install --python $rigPy @RigPackages
}

New-Item -ItemType Directory -Force $Tools | Out-Null
$paths = @()   # self-contained: its own COLMAP and ffmpeg, also when this machine has some (they may be old or without CUDA)
if ($SelfContained -or -not (Get-Command colmap -ErrorAction SilentlyContinue)) {
  $kind = if ($Cpu) { 'nocuda' } else { 'cuda' }
  $dir = Join-Path $Tools 'colmap'
  $which = Join-Path $dir 'sensorloom.txt'   # which build is there
  if (-not (Test-Path $which) -or (Get-Content $which -TotalCount 1) -ne "$Colmap $kind") {
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    Step "COLMAP $Colmap ($kind) -> $dir"
    $zip = Join-Path $Tools 'colmap.zip'
    Write-Host "Downloading $(if ($Cpu) { '128' } else { '415' }) MB (nothing is shown until it is done)..."
    Invoke-WebRequest -UseBasicParsing -OutFile $zip "https://github.com/colmap/colmap/releases/download/$Colmap/colmap-x64-windows-$kind.zip"
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $ColmapSha[$kind]) { Remove-Item $zip; Fail 'the COLMAP download is damaged (checksum); run setup.ps1 again' }
    Write-Host 'Unpacking (can take a few minutes)...'
    Expand-Archive -Force $zip $dir
    WriteText $which "$Colmap $kind`n"
    Remove-Item $zip
  }
  $paths += Join-Path $dir 'bin'
}
if ($SelfContained -or -not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  $ff = Join-Path $Tools 'ffmpeg'
  if (-not (Test-Path (Join-Path $ff 'ffmpeg.exe'))) {
    Step "ffmpeg -> $ff"
    New-Item -ItemType Directory -Force $ff | Out-Null
    $src = & $py -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'
    Copy-Item $src (Join-Path $ff 'ffmpeg.exe')
  }
  $paths += $ff
}

# ---- config\local.toml for what is not in its usual place
$toml = @()
$envs = @()
if ($Cpu -and -not $oldGpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { $toml += '[defaults]', 'platform = "cpu"', '' }   # a choice the runner has to know about
if ($paths) { $envs += ('PATH = "' + (($paths | ForEach-Object { Slash $_ }) -join ';') + ';${PATH}"') }
if ($SelfContained) { $envs += "TORCH_HOME = `"$(Slash (Join-Path $Tools 'torch'))`"" }
if ($envs) { $toml += @('[env]') + $envs + '' }
# Windows has no Python of its own (python.exe may only open the Store)
$toml += '[runtimes.system]', "python = `"$(Slash $py)`"", ''
if ($Venvs -ne (Join-Path $env:USERPROFILE 'venvs')) {
  $toml += '[runtimes.gs]', "python = `"$(Slash $py)`"", ''
  if ($Rig -or $SelfContained) { $toml += '[runtimes.rig]', "python = `"$(Slash (Join-Path $Venvs 'rig\Scripts\python.exe'))`"", '' }   # self-contained: also when added later
}
if ($toml) {
  $file = Join-Path $Root 'config\local.toml'
  $text = $toml -join "`n"
  if (Test-Path $file) {
    Step 'config\local.toml exists; make sure it has:'
  } else {
    WriteText $file "# Written by setup.ps1: this machine's paths (git-ignored).`n`n$text"
    Step 'Wrote config\local.toml'
  }
  Write-Host $text
}

Step 'Checking every module (bin\loom doctor)'
& (Join-Path $Root 'bin\loom.cmd') doctor
Write-Host "`nDone. Steps marked MISSING above list what they still need."
Write-Host 'Start the app: bin\loom-studio.exe'
if ($SelfContained) { Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue }   # some GB, only useful during setup
exit 0
