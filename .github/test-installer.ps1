# Installs with the setup .exe for real, trains a little with it, and uninstalls: your data must stay
# unless asked, and nothing outside the folder may be touched. For CI: it changes this user's settings.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$exe = (Get-ChildItem app\dist\*-setup.exe | Select-Object -First 1).FullName
$t = Join-Path $env:RUNNER_TEMP 'exe test'
New-Item -ItemType Directory -Force $t | Out-Null
$dir = Join-Path $t 'sensorloom'
$log = Join-Path $t 'log.txt'
function Check($ok, $what) { if ($ok) { Write-Host "ok   $what" } else { if (Test-Path $log) { Get-Content $log -Tail 15 }; throw "FAILED: $what" } }
# its exit code; a program that hangs (a message box nobody sees) is an error, not a wait
function Finish($p, $seconds) {
  $null = $p.Handle   # else ExitCode stays empty
  if (-not $p.WaitForExit($seconds * 1000)) {
    if (Test-Path $log) { Get-Content $log -Tail 20 | Write-Host }
    & taskkill /T /F /PID $p.Id | Out-Null
    throw "FAILED: $($p.ProcessName) did not end within $seconds s"
  }
  $p.ExitCode
}
function Install($to, $more) {
  Finish (Start-Process $exe -PassThru -ArgumentList (@('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/DIR=`"$to`"", "/LOG=`"$log`"") + $more)) 900
}
function Uninstall($more) {
  $rc = Finish (Start-Process (Join-Path $dir 'unins000.exe') -PassThru -ArgumentList (@('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=`"$log`"") + $more)) 300
  # it works from a copy of itself (_iu*.tmp) that can end a little later
  for ($i = 0; $i -lt 300 -and (Get-Process -Name '_iu*', '_unins*' -ErrorAction SilentlyContinue); $i++) { Start-Sleep 1 }
  $rc
}
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\SensorloomStudio_is1'
$link = Join-Path ([Environment]::GetFolderPath('Programs')) 'Sensorloom Studio.lnk'

# a folder with other files in it is refused
$other = Join-Path $t 'other'
New-Item -ItemType Directory -Force $other | Out-Null
Set-Content (Join-Path $other 'mine.txt') 'x'
Check ((Install $other @('/NOSETUP')) -ne 0) 'refuses a folder with other files'
Check (@(Get-ChildItem $other).Count -eq 1) 'leaves that folder alone'

Check ((Install $dir @()) -eq 0) 'installs'
foreach ($f in 'bin\loom-studio.exe', 'bin\loom_raster.dll', 'venvs\3dgs\Scripts\python.exe', 'tools\uv\uv.exe', 'tools\colmap\bin\colmap.exe', 'tools\colmap\bin\msvcp140.dll', 'tools\ffmpeg\ffmpeg.exe', 'config\local.toml') { Check (Test-Path (Join-Path $dir $f)) $f }
Get-Content (Join-Path $dir 'config\local.toml')
Check (Test-Path $key) 'is listed under Settings > Apps'
Check (Test-Path $link) 'is in the Start menu'
$base = & (Join-Path $dir 'venvs\3dgs\Scripts\python.exe') -c 'import sys; print(sys.base_prefix)'
Check ($base -like "$dir*") "has its own Python ($base)"
$said = (& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $dir 'setup.ps1')) -join "`n"
Write-Host $said
Check ($LASTEXITCODE -eq 0 -and (Get-Content (Join-Path $dir 'config\setup-options') -Raw) -match '-SelfContained') 'setup.ps1 run again by hand stays inside the folder'
$loom = Join-Path $dir 'bin\loom.cmd'
Check ($said -notmatch 'MISSING +slam' -and $said -match 'slam\.loop2d +not chosen') 'steps for ROS recordings, not chosen here, are not reported as missing'
$photos = "$PWD\data\in\sample-tree"
Push-Location $dir   # else the runner takes the checkout this test runs in
& $loom pipeline pipelines/colmap_to_splat.toml --input "dataset=$photos" --name exe --set train.iterations=30 --set train.max_width=320
$rc = $LASTEXITCODE
Pop-Location
Check ($rc -eq 0 -and (Test-Path (Join-Path $dir 'data\out\exe\train\splat.ply'))) 'trains'
Check ((Get-ChildItem "$photos\images").Count -gt 100) 'the input photos are still there'

# a folder link inside the data, as runs have them
$outside = Join-Path $t 'outside'
New-Item -ItemType Directory -Force $outside | Out-Null
Set-Content (Join-Path $outside 'photo.jpg') 'x'
New-Item -ItemType Junction -Path (Join-Path $dir 'data\out\link') -Target $outside | Out-Null
New-Item -ItemType Junction -Path (Join-Path $dir 'tools\link') -Target $outside | Out-Null

Check ((Uninstall @()) -eq 0) 'uninstalls'
Check (((Get-ChildItem $dir -Force).Name -join ',') -eq 'data') "leaves only data ($((Get-ChildItem $dir -Force).Name -join ', '))"
Check (Test-Path (Join-Path $dir 'data\out\exe\train\splat.ply')) 'keeps the splats'
Check (-not (Test-Path $key) -and -not (Test-Path $link)) 'is gone from Settings and the Start menu'

Check ((Install $dir @('/NOSETUP')) -eq 0) 'installs again next to the kept data'
Check ((Uninstall @('/DELETEDATA')) -eq 0) 'uninstalls with the data'
Check (-not (Test-Path $dir)) 'leaves nothing'
Check (Test-Path (Join-Path $outside 'photo.jpg')) 'never follows links out of its folder'
Write-Host 'installer: all checks passed'
exit 0
