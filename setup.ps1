<#
Sets up Sensorloom on Windows: the Python environments the modules run in, COLMAP and ffmpeg, then
checks the machine (bin\loom doctor). Nothing needs administrator rights.

  powershell -ExecutionPolicy Bypass -File setup.ps1          NVIDIA GPU if there is one, else CPU
  ... setup.ps1 -Cpu                                          CPU only, also with a GPU
  ... setup.ps1 -Rig                                          also ROS 1 / ROS 2 recordings: sensor rigs (LiDAR,
                                                              cameras, IMU) or only a camera; no ROS needed

  ... setup.ps1 -SelfContained                                everything inside this folder (venvs\, tools\):
                                                              Python, PyTorch, COLMAP, caches. What the
                                                              .exe installer uses, so removing it leaves nothing

Options: -Venvs DIR (default %USERPROFILE%\venvs), -Tools DIR (default %LOCALAPPDATA%\sensorloom\tools)
Safe to rerun, also after a new graphics card or driver: what is there already is kept or repaired. Paths
it chose are written to config\local.toml (created if missing; later only its own choice of the CPU is
changed). Inria 3DGS and NVIDIA 3DGUT are Linux only.
#>
param([switch]$Cpu, [switch]$Rig, [switch]$SelfContained, [switch]$Pause, [string]$Venvs = (Join-Path $env:USERPROFILE 'venvs'), [string]$Tools = (Join-Path $env:LOCALAPPDATA 'sensorloom\tools'))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with its bar
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12   # an older Windows 10 does not offer it by itself
$Root = $PSScriptRoot

# Same versions as setup.sh
$Torch = 'torch==2.14.1', 'torchvision==0.29.1'
$Gsplat = '1.5.3'
$Runtime = 'msvc-runtime==14.51.36231'   # see UseRuntime
$Packages = 'torchmetrics==1.8.2', 'transformers==5.27.1', 'scikit-image==0.26.0', 'fast-simplification==0.2.0', 'pycolmap', 'numpy', 'scipy', 'opencv-python-headless', 'pillow', 'plyfile', 'tqdm', 'joblib', 'ninja', 'setuptools', 'wheel', 'imageio-ffmpeg', $Runtime
$RigPackages = 'rosbags==0.11.11', 'rko-lio==0.4.3', 'kiss-icp==1.3.0', 'av==19.1.0', 'numpy', 'scipy', 'opencv-python-headless', 'pillow', $Runtime
$Python = 'cpython-3.12-windows-x86_64-none'   # also on Windows on ARM, which runs it: not every package exists for ARM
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
# A program's output, nothing if it failed. Its error text must not reach PowerShell 5.1, which would stop at it.
function Ask($exe) {
  $ErrorActionPreference = 'Continue'
  $out = & $exe @args 2>$null
  if ($LASTEXITCODE -eq 0) { $out }
}
$notes = @()   # said again at the end, where they are seen
function Note($t) { $script:notes += $t; Write-Host "note: $t" -ForegroundColor Yellow }
function WriteText($path, $text) { [IO.File]::WriteAllText($path, $text) }   # UTF-8 without a byte order mark
function Slash($p) { $p.Replace('\', '/') }

# The card the runner uses too (choose_gpu in app\core\src\util.rs): the one with the most memory of those
# CUDA 13 supports; if there is none, of all. $visible: CUDA_VISIBLE_DEVICES (numbers or UUIDs).
function ChooseGpu($lines, $visible) {
  $only = @("$visible" -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
  $best = $null; $i = -1
  foreach ($l in $lines) {
    if ("$l" -notmatch '^\s*(.+?), (.+), ([^,]+), ([^,]+)$') { continue }
    $i++
    $g = @{ Uuid = $Matches[1]; Name = $Matches[2]; Mib = 0; Arch = ''; Old = $false }
    $mib = $Matches[3].Trim(); $cap = $Matches[4].Trim()
    if ($mib -match '^\d+$') { $g.Mib = [long]$mib }
    if ($cap -match '^\d+\.\d+$') { $g.Arch = $cap; $g.Old = [version]$cap -lt [version]'7.5' }
    if ($only -and -not ($only | Where-Object { $_ -eq "$i" -or ($_.Length -gt 4 -and $g.Uuid.StartsWith($_, 'Ordinal')) })) { continue }
    if (-not $best -or ($best.Old -and -not $g.Old) -or ($best.Old -eq $g.Old -and $g.Mib -gt $best.Mib)) { $best = $g }
  }
  $best
}

# A venv whose Python starts; one that no longer does (the folder was moved, its Python was removed) is made again.
function Venv($dir) {
  $exe = Join-Path $dir 'Scripts\python.exe'
  if (Test-Path $exe) {
    try { if ((Ask $exe -c 'print(1)') -eq '1') { return } } catch { }   # not a program (damaged): cannot even be started
    if (Test-Path (Join-Path $dir 'pyvenv.cfg')) {
      Write-Host 'The Python in it does not start: making it again'
      Remove-Item -Recurse -Force $dir
    }
  }
  Run uv venv --python $Python $dir
}

# PyTorch, COLMAP and others need Microsoft's Visual C++ runtime (msvcp140.dll, ...). A new Windows does not
# have it, and its installer takes administrator rights. The package msvc-runtime puts the files into the
# venv's Scripts folder; Python reads this .pth file at every start and then finds them there.
function UseRuntime($dir) {
  WriteText (Join-Path $dir 'Lib\site-packages\sensorloom-runtime.pth') "import os, sys; os.add_dll_directory(os.path.join(sys.prefix, 'Scripts'))`n"
}

Step 'Checking the basics'
$cpuAsked = [bool]$Cpu   # not: no usable GPU found
$gpu = $null; $oldDriver = $false
if (-not $Cpu) {
  $smi = (Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
  if (-not $smi) { $smi = Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe' }   # where old drivers have it
  $driver = ''
  if (Test-Path $smi) {
    $list = Ask $smi '--query-gpu=uuid,name,memory.total,compute_cap' '--format=csv,noheader,nounits'
    $driver = "$(Ask $smi '--query-gpu=driver_version' '--format=csv,noheader' | Select-Object -First 1)".Trim()
    $gpu = ChooseGpu $list $env:CUDA_VISIBLE_DEVICES
    # a driver from before 2022 does not know compute_cap
    if (-not $list -and $driver) { $gpu = @{ Name = "$(Ask $smi '--query-gpu=name' '--format=csv,noheader' | Select-Object -First 1)"; Arch = ''; Old = $false } }
  }
  if ($gpu -and $gpu.Old) {
    Write-Host "$($gpu.Name) is too old for CUDA 13 (it needs a GTX 16 / RTX 20 series card or newer): setting up for the CPU."
    $Cpu = $true
  } elseif ($gpu) {
    Write-Host "GPU: $($gpu.Name) $($gpu.Arch)"
    if ($driver -match '^(\d+)\.' -and [int]$Matches[1] -lt 580) {
      $oldDriver = $true
      Note "the NVIDIA driver $driver is too old: training on the GPU needs 580 or newer. Update it (nvidia.com/drivers), then restart the computer."
    }
  } else {
    Write-Host 'No usable NVIDIA GPU found (nvidia-smi): setting up for the CPU.'
    $Cpu = $true
    # a card without a working driver still says who made it
    $cards = @(); try { $cards = @(Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -match 'VEN_10DE' }) } catch { }
    if ($cards -and -not $driver) { Note 'this computer has an NVIDIA card, but its driver is missing or does not work. Install it (nvidia.com/drivers), restart the computer and run this setup again to use the card.' }
  }
}
$index = if ($Cpu) { 'cpu' } else { 'cu130' }
$kind = if ($Cpu) { 'nocuda' } else { 'cuda' }
$gs = Join-Path $Venvs '3dgs'
$py = Join-Path $gs 'Scripts\python.exe'

foreach ($o in $env:OneDrive, $env:OneDriveConsumer, $env:OneDriveCommercial) {
  if ($o -and "$(Slash $Root)/".StartsWith("$(Slash $o)/", 'OrdinalIgnoreCase')) { Note "$Root is in OneDrive, which uploads everything in it (many GB) and can lock files during a run. Better move it, e.g. to $env:USERPROFILE\sensorloom, and run setup.ps1 there."; break }
}
if ($Root -match '[^\x00-\x7F]') { Note "the folder name $Root has letters that some programs (OpenCV, COLMAP) cannot open. If a step finds no pictures, move the folder, e.g. to $env:SystemDrive\sensorloom, and run setup.ps1 there." }
if ([Math]::Max($gs.Length, $Tools.Length) -gt 120) { Note "the folder name is long ($gs): Windows stops at 260 characters, so some files may not open. If a step fails, use a shorter folder." }
if (-not (Test-Path (Join-Path $gs "Lib\site-packages\torch-*+$index.dist-info"))) {
  $need = if ($Cpu) { 3 } else { 8 }
  $free = $null; try { $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($gs))).AvailableFreeSpace / 1GB } catch { }   # a network folder
  if ($free -ne $null -and $free -lt $need) { Fail ('{0} has {1:0.0} GB free; this needs about {2} GB. Make room, then run it again.' -f [IO.Path]::GetPathRoot($gs), $free, $need) }
}

# remembered, so updates (scripts\install.ps1) set up the same environments again
New-Item -ItemType Directory -Force (Join-Path $Root 'config') | Out-Null
$opts = @(); if ($cpuAsked) { $opts += '-Cpu' }; if ($Rig) { $opts += '-Rig' }; if ($SelfContained) { $opts += '-SelfContained' }
WriteText (Join-Path $Root 'config\setup-options') ($opts -join ' ')

# ---- config\local.toml for what is not in its usual place
# self-contained: its own COLMAP and ffmpeg, also when this machine has some (they may be old or without CUDA)
$ownColmap = $SelfContained -or -not (Get-Command colmap -ErrorAction SilentlyContinue)
$ownFfmpeg = $SelfContained -or -not (Get-Command ffmpeg -ErrorAction SilentlyContinue)
$paths = @(); if ($ownColmap) { $paths += Join-Path $Tools 'colmap\bin' }; if ($ownFfmpeg) { $paths += Join-Path $Tools 'ffmpeg' }
$toml = @()
$envs = @()
if ($paths) { $envs += ('PATH = "' + (($paths | ForEach-Object { Slash $_ }) -join ';') + ';${PATH}"') }
if ($SelfContained) { $envs += "TORCH_HOME = `"$(Slash (Join-Path $Tools 'torch'))`"" }
if ($envs) { $toml += @('[env]') + $envs + '' }
# Windows has no Python of its own (python.exe may only open the Store)
$toml += '[runtimes.system]', "python = `"$(Slash $py)`"", ''
if ($Venvs -ne (Join-Path $env:USERPROFILE 'venvs')) {
  $toml += '[runtimes.gs]', "python = `"$(Slash $py)`"", ''
  if ($Rig -or $SelfContained) { $toml += '[runtimes.rig]', "python = `"$(Slash (Join-Path $Venvs 'rig\Scripts\python.exe'))`"", '' }   # self-contained: also when added later
}
$text = $toml -join "`n"
$head = "# Written by setup.ps1: this machine's paths (git-ignored).`n`n"
$cpuText = "[defaults]`nplatform = `"cpu`"`n`n"   # -Cpu: the runner would take the GPU if there is one
$file = Join-Path $Root 'config\local.toml'
if (Test-Path $file) {
  # one setup.ps1 wrote: the choice of the CPU follows this run. Anything else in it is the user's
  $old = [IO.File]::ReadAllText($file).Replace("`r`n", "`n")
  $rest = if ($old.StartsWith($head)) { $old.Substring($head.Length) } else { $null }
  if ($rest -ne $null -and -not $cpuAsked -and $rest.StartsWith($cpuText)) {
    WriteText $file ($head + $rest.Substring($cpuText.Length))
    Write-Host 'config\local.toml: no longer set to the CPU'
  } elseif ($rest -ne $null -and $cpuAsked -and $rest -notmatch '(?m)^\s*\[defaults\]') {
    WriteText $file ($head + $cpuText + $rest)
    Write-Host 'config\local.toml: set to the CPU'
  } elseif ($cpuAsked -and $old -notmatch '(?m)^\s*platform\s*=\s*"cpu"') {
    Note 'config\local.toml is yours: to stay on the CPU, put  platform = "cpu"  under  [defaults]  in it.'
  } elseif (-not $cpuAsked -and -not $Cpu -and $old -match '(?m)^\s*platform\s*=\s*"cpu"') {
    Note 'config\local.toml says  platform = "cpu", so runs do not use the GPU. Remove that line to use it.'
  }
  $missing = @($toml | Where-Object { $_ -and -not $old.Contains($_) })
  if ($missing) { Note "config\local.toml exists and is kept; make sure it has:`n$text" }
} else {
  if ($cpuAsked) { $text = $cpuText + $text }
  WriteText $file ($head + $text)
  Step 'Wrote config\local.toml'
  Write-Host $text
}

if ($env:LOOM_SETUP_CHECK) {   # .github\test-setup.ps1: only what was decided, nothing is downloaded
  Write-Host "decided: torch=$index colmap=$kind arch=$(if ($gpu) { $gpu.Arch }) gpu=$(if ($gpu) { $gpu.Name }) notes=$($notes.Count)"
  exit 0
}

$getUv = "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; irm https://astral.sh/uv/install.ps1 | iex"
if ($SelfContained) {
  # its own uv, also when this user has one: the same on every machine
  if (-not (Test-Path (Join-Path $env:UV_UNMANAGED_INSTALL 'uv.exe'))) {
    Step 'Getting uv (the Python package manager)'
    Run powershell -NoProfile -ExecutionPolicy Bypass -Command $getUv
  }
} elseif (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  $env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Step 'Installing uv (the Python package manager) for this user'
    Run powershell -NoProfile -ExecutionPolicy Bypass -Command $getUv
  }
}

Step "gs environment: $gs"
Venv $gs
# with its build (+cpu, +cu130): else the other one counts as installed, e.g. after a GPU was added
$Torch = $Torch | ForEach-Object { "$_+$index" }
Run uv pip install --python $py @Torch --index-url "https://download.pytorch.org/whl/$index"
# before 0.12 it was opencv-python, which needs Windows' media programs (the N editions have none); the two share their files
$null = Ask uv pip show -q --python $py opencv-python
if ($LASTEXITCODE -eq 0) { Run uv pip uninstall --python $py opencv-python opencv-python-headless }
Run uv pip install --python $py @Packages
UseRuntime $gs
if ($Cpu) {
  Run uv pip install --python $py "gsplat==$Gsplat"
} else {
  # gsplat has GPU code that must be compiled for this torch: releases bring it compiled in wheels\
  # one that does not load is replaced: it was compiled for the torch of an earlier version, or on this
  # computer for another card
  $stamp = Join-Path $gs 'sensorloom-gsplat.txt'   # the architectures, if compiled here
  $archs = if ($gpu.Arch) { $gpu.Arch } else { '7.5;8.0;8.6;8.9;9.0;12.0+PTX' }
  $null = Ask $py -c 'import torch, gsplat.csrc'
  if ($LASTEXITCODE -ne 0 -or ((Test-Path $stamp) -and [IO.File]::ReadAllText($stamp) -ne $archs)) {
    Remove-Item $stamp -ErrorAction SilentlyContinue
    $wheel = Get-ChildItem (Join-Path $Root 'wheels') -Filter 'gsplat-*win_amd64.whl' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($wheel) {
      Run uv pip install --python $py --reinstall-package gsplat $wheel.FullName
    } else {
      Step 'Compiling gsplat (needs Visual Studio Build Tools with C++ and the CUDA 13 toolkit; some minutes)'
      if (-not $env:CUDA_PATH) { Fail 'CUDA toolkit not found (CUDA_PATH). Install CUDA 13 from NVIDIA, use a Sensorloom release (it brings gsplat compiled), or run setup.ps1 -Cpu.' }
      $env:TORCH_CUDA_ARCH_LIST = $archs
      $tmp = Join-Path ([IO.Path]::GetTempPath()) ('gsplat-' + [Guid]::NewGuid().ToString('N'))
      Run $py (Join-Path $Root 'scripts\gsplat_source.py') $tmp
      Run uv pip install --python $py --reinstall-package gsplat --no-build-isolation (Join-Path $tmp "gsplat-$Gsplat")
      Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
      WriteText $stamp $archs
    }
    Run $py -c 'import torch, gsplat.csrc'   # shows why, if it does not load
  }
  if (-not $oldDriver -and (Ask $py -c 'import torch; print(torch.cuda.is_available())') -ne 'True') {
    Note 'PyTorch does not see the NVIDIA GPU yet. Restart the computer; if that does not help, install the newest driver (nvidia.com/drivers).'
  }
}

if ($Rig) {
  $rigPy = Join-Path $Venvs 'rig\Scripts\python.exe'
  Step "rig environment: $(Join-Path $Venvs 'rig') (rosbags, rko-lio, KISS-ICP)"
  Venv (Join-Path $Venvs 'rig')
  Run uv pip install --python $rigPy @RigPackages
  UseRuntime (Join-Path $Venvs 'rig')
}

New-Item -ItemType Directory -Force $Tools | Out-Null
if ($ownColmap) {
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
  # Microsoft's runtime (UseRuntime): Windows looks for it next to the program
  foreach ($f in 'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'vcomp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
    if (-not (Test-Path (Join-Path $dir "bin\$f"))) { Copy-Item (Join-Path $gs "Scripts\$f") (Join-Path $dir 'bin') }
  }
}
if ($ownFfmpeg) {
  $ff = Join-Path $Tools 'ffmpeg'
  if (-not (Test-Path (Join-Path $ff 'ffmpeg.exe'))) {
    Step "ffmpeg -> $ff"
    New-Item -ItemType Directory -Force $ff | Out-Null
    # copied by Python: a path with accents does not survive the way through PowerShell 5.1
    Run $py -c 'import glob, imageio_ffmpeg, os, shutil, sys; shutil.copyfile(glob.glob(os.path.join(os.path.dirname(imageio_ffmpeg.__file__), sys.argv[1]))[0], sys.argv[2])' 'binaries/ffmpeg*.exe' (Join-Path $ff 'ffmpeg.exe')
  }
}

Step 'Checking every module (bin\loom doctor)'
$noRig = -not (Test-Path (Join-Path $Venvs 'rig\Scripts\python.exe'))   # what was not chosen is no problem
Push-Location $Root   # else it checks another copy of Sensorloom, when setup is started from there
& (Join-Path $Root 'bin\loom.cmd') doctor | ForEach-Object {
  if ($noRig) { $_ -replace '^MISSING  (\S+)  rig runtime: .*', '-        $1  not chosen (ROS recordings: -Rig)' } else { $_ }
}
Pop-Location
Write-Host "`nDone. Steps marked MISSING above list what they still need."
Write-Host 'Start the app: bin\loom-studio.exe'
if ($SelfContained) { Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue }   # some GB, only useful during setup
Remove-Item -Force (Join-Path $Root 'config\setup-unfinished') -ErrorAction SilentlyContinue   # from scripts\install.ps1
if ($notes) {
  Write-Host "`nStill to do:" -ForegroundColor Yellow
  $notes | ForEach-Object { Write-Host "- $_" -ForegroundColor Yellow }
  if ($Pause) { Read-Host "`nPress Enter to close" | Out-Null }
}
exit 0
