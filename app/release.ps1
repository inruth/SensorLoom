<#
Builds Sensorloom Studio on Windows and packages it: app\dist\sensorloom-<version>-windows-x86_64.zip
(+ .sha256), the repo at HEAD plus bin\loom-studio.exe, bin\loom-cli.exe and bin\loom_raster.dll.
A gsplat wheel in -Wheels (built by .github/workflows/release.yml) goes into wheels\, so users need
no compiler. -Installer also makes sensorloom-<version>-windows-x86_64-setup.exe with Inno Setup
(app\windows\sensorloom.iss). The Linux bundle is app/release.sh.
#>
param([switch]$NoTest, [switch]$Installer, [string]$Wheels = '')
$ErrorActionPreference = 'Stop'
$app = $PSScriptRoot
$root = Split-Path $app
$version = [regex]::Match((Get-Content (Join-Path $app 'Cargo.toml') -Raw), '(?ms)^\[workspace\.package\].*?^version\s*=\s*"(.*?)"').Groups[1].Value
if (-not $version) { throw 'no version in [workspace.package] of app/Cargo.toml' }
$name = "sensorloom-$version-windows-x86_64"
function Run($exe) { & $exe @args; if ($LASTEXITCODE -ne 0) { throw "$exe $args failed" } }

Push-Location $app
try {
  Run cargo build --release --locked
  if (-not $NoTest) { Run cargo test --release --locked }
} finally { Pop-Location }

$dist = Join-Path $app 'dist'
$stage = Join-Path $dist $name
Remove-Item -Recurse -Force $stage, "$stage.zip", "$stage.zip.sha256" -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $dist | Out-Null
Run git -C $root archive --format=zip --prefix="$name/" -o "$stage.src.zip" HEAD
Expand-Archive "$stage.src.zip" $dist
Remove-Item "$stage.src.zip"
# Inria 3DGS is Linux only, and its paths come close to the 260 characters Windows allows
Remove-Item -Recurse -Force (Join-Path $stage 'vendor')
Copy-Item (Join-Path $app 'target\release\loom-studio.exe'), (Join-Path $app 'target\release\loom-cli.exe'), (Join-Path $app 'target\release\loom_raster.dll') (Join-Path $stage 'bin')
if ($Wheels) {
  New-Item -ItemType Directory (Join-Path $stage 'wheels') | Out-Null
  Copy-Item (Join-Path $Wheels 'gsplat-*.whl') (Join-Path $stage 'wheels')
}
# a new Windows does not have Microsoft's Visual C++ runtime: it has to be inside (app\.cargo\config.toml)
foreach ($f in 'loom-studio.exe', 'loom-cli.exe', 'loom_raster.dll') {
  if ([Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes((Join-Path $stage "bin\$f"))) -match '(?i)(vcruntime|msvcp)140\w*\.dll') { throw "$f needs $($Matches[0]): it was not built with app\.cargo\config.toml" }
}
$commit = (& git -C $root rev-parse HEAD)
$built = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
[IO.File]::WriteAllText((Join-Path $stage 'VERSION'), "$version`ncommit $commit`nbuilt $built on Windows x86_64`n")
Compress-Archive $stage "$stage.zip"
$hash = (Get-FileHash "$stage.zip" -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$stage.zip.sha256", "$hash  $name.zip`n")
Write-Host "release: $stage.zip"
if ($Installer) {
  $iscc = Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'
  if (-not (Test-Path $iscc)) { throw 'Inno Setup 6 not found (jrsoftware.org)' }
  Run $iscc /Qp "/DVersion=$version" "/DStage=$stage" "/O$dist" "/F$name-setup" (Join-Path $app 'windows\sensorloom.iss')
  $hash = (Get-FileHash "$stage-setup.exe" -Algorithm SHA256).Hash.ToLower()
  [IO.File]::WriteAllText("$stage-setup.exe.sha256", "$hash  $name-setup.exe`n")
  Write-Host "release: $stage-setup.exe"
}
