# What setup.ps1 decides on other computers: a made-up nvidia-smi answers for them, nothing is downloaded
# (LOOM_SETUP_CHECK). Also what it does to a config\local.toml that is there already. For CI.
$ErrorActionPreference = 'Stop'
$t = Join-Path ([IO.Path]::GetTempPath()) ('setup test Zo' + [char]0xEB + ' ' + [Guid]::NewGuid().ToString('N').Substring(0, 6))   # spaces and an accent
$bin = Join-Path $t 'bin'
$r = $t -replace '[^ -~]', 'e'   # the program itself: only spaces
New-Item -ItemType Directory -Force $bin, (Join-Path $t 'home'), (Join-Path $t 'repo'), (Join-Path $r 'repo') | Out-Null
foreach ($d in $t, $r) { Copy-Item (Join-Path (Split-Path $PSScriptRoot) 'setup.ps1') (Join-Path $d 'repo') }
$setup = Join-Path $r 'repo/setup.ps1'
$toml = Join-Path $r 'repo/config/local.toml'
$shell = (Get-Process -Id $PID).Path   # the PowerShell this runs in
$keep = @{}; foreach ($n in 'PATH', 'USERPROFILE', 'LOCALAPPDATA', 'ProgramFiles', 'OneDrive') { $keep[$n] = [Environment]::GetEnvironmentVariable($n) }
$env:LOOM_SETUP_CHECK = '1'
$env:USERPROFILE = Join-Path $t 'home'; $env:LOCALAPPDATA = Join-Path $t 'home'; $env:ProgramFiles = Join-Path $t 'none'
$env:PATH = $bin + [IO.Path]::PathSeparator + $env:PATH
$script:bad = 0

# $cards: what nvidia-smi lists ("uuid, name, MiB, compute capability"); $driver; $code: its exit code
function Smi($cards, $driver, $code = 0, $capCode = $code) {
  [IO.File]::WriteAllText((Join-Path $bin 'cards.txt'), ($cards -join "`r`n") + "`r`n")
  [IO.File]::WriteAllText((Join-Path $bin 'driver.txt'), "$driver`r`n")
  if ($env:OS -eq 'Windows_NT') {
    $s = "@echo off`r`necho oops 1>&2`r`necho %*| findstr compute_cap >nul`r`nif not errorlevel 1 goto cap`r`ntype `"%~dp0driver.txt`"`r`nexit /b $code`r`n:cap`r`ntype `"%~dp0cards.txt`"`r`nexit /b $capCode`r`n"
    [IO.File]::WriteAllText((Join-Path $bin 'nvidia-smi.cmd'), $s)
  } else {
    $s = "#!/bin/sh`necho oops >&2`nd=`"`$(dirname `"`$0`")`"`ncase `"`$*`" in *compute_cap*) cat `"`$d/cards.txt`"; exit $capCode;; esac`ncat `"`$d/driver.txt`"`nexit $code`n"
    [IO.File]::WriteAllText((Join-Path $bin 'nvidia-smi'), $s); & chmod +x (Join-Path $bin 'nvidia-smi')
  }
}
function Expect($what, $want, [string[]]$more = @()) {
  $a = @('-NoProfile'); if ($env:OS -eq 'Windows_NT') { $a += '-ExecutionPolicy', 'Bypass' }
  $out = (& $shell @a -File $setup @more) -join "`n"
  if ($LASTEXITCODE -eq 0 -and $out -match $want) { Write-Host "ok   $what" } else { Write-Host "FAILED: $what`n  expected: $want`n$out"; $script:bad++ }
}
function Toml($what, $want) {
  $s = [IO.File]::ReadAllText($toml)
  if ($s -match $want) { Write-Host "ok   $what" } else { Write-Host "FAILED: $what`n  expected: $want`n$s"; $script:bad++ }
}

try {
  # ---- cards
  Smi 'GPU-aaaa1111, NVIDIA GeForce RTX 5090, 32607, 12.0' '581.57'
  Expect 'RTX 5090' 'decided: torch=cu130 colmap=cuda arch=12\.0 gpu=NVIDIA GeForce RTX 5090 notes=0'
  Smi 'GPU-aaaa1111, NVIDIA GeForce RTX 2060, 6144, 7.5' '580.88'
  Expect 'RTX 2060' 'decided: torch=cu130 colmap=cuda arch=7\.5 .* notes=0'
  Smi @('GPU-aaaa1111, NVIDIA GeForce GTX 1080 Ti, 11264, 6.1', 'GPU-bbbb2222, NVIDIA GeForce RTX 4060, 8188, 8.9') '580.88'
  Expect 'an old card first, with more memory' 'decided: torch=cu130 colmap=cuda arch=8\.9 gpu=NVIDIA GeForce RTX 4060'
  Smi @('GPU-aaaa1111, NVIDIA GeForce RTX 3060, 12288, 8.6', 'GPU-bbbb2222, NVIDIA GeForce RTX 5080, 16303, 12.0') '581.57'
  Expect 'the card with the most memory' 'arch=12\.0'
  $env:CUDA_VISIBLE_DEVICES = '0'
  Expect 'CUDA_VISIBLE_DEVICES as a number' 'arch=8\.6'
  $env:CUDA_VISIBLE_DEVICES = 'GPU-bbbb'
  Expect 'CUDA_VISIBLE_DEVICES as a UUID' 'arch=12\.0'
  $env:CUDA_VISIBLE_DEVICES = $null
  Smi 'GPU-aaaa1111, NVIDIA GeForce GTX 1070, 8192, 6.1' '580.88'
  Expect 'only an old card' 'too old for CUDA 13[\s\S]*decided: torch=cpu colmap=nocuda'
  Smi 'GPU-aaaa1111, NVIDIA GeForce RTX 3070, 8192, 8.6' '566.36'
  Expect 'an old driver' 'driver 566\.36 is too old[\s\S]*decided: torch=cu130 .* notes=1'
  Smi 'Field "compute_cap" is not a valid field to query.' '472.12' 0 2
  Expect 'a driver that does not know compute_cap' 'driver 472\.12 is too old[\s\S]*decided: torch=cu130 .* notes=1'
  $broken = 'NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver.'
  Smi $broken $broken 9
  Expect 'a driver that does not work' 'No usable NVIDIA GPU[\s\S]*decided: torch=cpu colmap=nocuda'
  Toml 'that is not a choice of the CPU' '^(?![\s\S]*platform)'

  # ---- config\local.toml
  Remove-Item $toml
  Smi 'GPU-aaaa1111, NVIDIA GeForce RTX 4070, 12282, 8.9' '580.88'
  Expect 'asked for the CPU' 'decided: torch=cpu' '-Cpu'
  Toml 'the runner knows' '\[defaults\]\nplatform = "cpu"\n\n\['
  Expect 'then for the GPU' 'no longer set to the CPU[\s\S]*decided: torch=cu130 .* notes=0'
  Toml 'the runner knows that too' '^# Written by setup\.ps1[^\n]*\n\n\[(?!defaults)'
  Expect 'and back' 'set to the CPU[\s\S]*decided: torch=cpu .* notes=0' '-Cpu'
  Toml 'once' '^(?![\s\S]*platform[\s\S]*platform)[\s\S]*platform = "cpu"'
  Toml 'accents in paths stay' ('python = "[^"]*Zo' + [char]0xEB)
  $mine = "# mine`n[defaults]`nplatform = `"cpu`"`n"
  [IO.File]::WriteAllText($toml, $mine)
  Expect 'a file of the user' 'runs do not use the GPU[\s\S]*decided: torch=cu130'
  Toml 'is not touched' ('^' + [regex]::Escape($mine) + '$')
  Remove-Item $toml
  Expect 'inside its folder' 'decided: torch=cu130' '-SelfContained'
  Toml 'has its own paths' 'repo/venvs/3dgs/Scripts/python\.exe"[\s\S]*\[runtimes\.rig\]'
  $env:OneDrive = $r
  Expect 'in OneDrive' 'is in OneDrive[\s\S]*notes=1'
  $env:OneDrive = $null
  $setup = Join-Path $t 'repo/setup.ps1'
  Expect 'a folder with accents' 'cannot open[\s\S]*notes=1'
} finally {
  $env:LOOM_SETUP_CHECK = $null; $env:CUDA_VISIBLE_DEVICES = $null
  foreach ($n in $keep.Keys) { [Environment]::SetEnvironmentVariable($n, $keep[$n]) }
  Remove-Item -Recurse -Force $t, $r -ErrorAction SilentlyContinue
}
if ($script:bad) { Write-Host "error: $($script:bad) checks of setup.ps1 FAILED"; exit 1 }
Write-Host 'setup.ps1: all checks passed'
exit 0
