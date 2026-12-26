# The PowerShell installer on the bundle just built: install, update and roll back. For CI.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$zip = (Get-ChildItem app\dist\*.zip | Select-Object -First 1).FullName
$dir = Join-Path $env:RUNNER_TEMP 'sl'
scripts\install.ps1 -Zip $zip -Dir $dir -NoSetup -NoShortcut
if (-not (Test-Path "$dir\config\setup-unfinished")) { throw 'FAILED: a setup that was not done is not remembered' }
Set-Content "$dir\data\mine.txt" 'x'
scripts\install.ps1 -Zip $zip -Dir $dir -NoSetup -Update
scripts\install.ps1 -Dir $dir -Rollback
foreach ($f in 'data\mine.txt', 'bin\loom-studio.exe', 'bin\loom_raster.dll', 'VERSION') { if (-not (Test-Path "$dir\$f")) { throw "FAILED: $f is gone" } }
Push-Location $dir
& bin\loom.cmd list
if ($LASTEXITCODE -ne 0) { throw 'FAILED: bin\loom of the bundle does not run' }
Pop-Location
# Windows stops at 260 characters: leave room for long user names
$long = Get-ChildItem $dir -Recurse -File | ForEach-Object { $_.FullName.Length - $dir.Length } | Sort-Object -Descending | Select-Object -First 1
if ($long -gt 130) { throw "FAILED: a path in the bundle has $long characters" }
exit 0
