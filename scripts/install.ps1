<#
Installs or updates Sensorloom on Windows from its GitHub releases. One line, nothing to build:

  irm https://raw.githubusercontent.com/inruth/SensorLoom/main/scripts/install.ps1 | iex

First install: downloads the newest release into %USERPROFILE%\sensorloom, checks its checksum, runs
setup.ps1 (Python environments, COLMAP, ffmpeg) and adds Sensorloom Studio to the Start menu.
Update (also what the app's "Update" button runs): the program files are swapped for the new ones, the
old ones stay in <dir>.previous; data\, local\ and config\local.toml are not touched. setup.ps1 then
runs again with the options you first gave it.

  powershell -ExecutionPolicy Bypass -File install.ps1 [-Dir DIR] [-Version vX.Y.Z] [-Update] [-Rollback]
             [-NoSetup] [-NoShortcut] [-Zip FILE] [-Setup '-Rig']
#>
param([string]$Dir = (Join-Path $env:USERPROFILE 'sensorloom'), [string]$Version = '', [switch]$Update, [switch]$Rollback,
  [switch]$NoSetup, [switch]$NoShortcut, [string]$Zip = '', [string]$Setup = '')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Repo = 'inruth/SensorLoom'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Say($t) { Write-Host "`n== $t" }
function Installed($d) { $f = Join-Path $d 'VERSION'; if (Test-Path $f) { (Get-Content $f -TotalCount 1).Trim() } else { '' } }

# Yours: never moved by an update
$Keep = 'data', 'local', 'venvs', 'tools'   # venvs, tools: setup.ps1 -SelfContained
$KeepRoot = 'unins*'                        # the .exe installer's uninstaller
$KeepConfig = 'local.toml', 'setup-options'

# Move the program files of $from to $to. File by file: Windows lets a running program's file be
# renamed (the app may be open), but not a folder it is in.
function MoveProgram($from, $to) {
  foreach ($f in Get-ChildItem -LiteralPath $from -Recurse -File -Force) {
    $rel = $f.FullName.Substring($from.Length).TrimStart('\', '/')
    $parts = $rel -split '[\\/]'
    if ($parts[0] -in $Keep -or ($parts.Count -eq 1 -and $rel -like $KeepRoot)) { continue }
    if ($parts[0] -eq 'config' -and $parts.Count -eq 2 -and $parts[1] -in $KeepConfig) { continue }
    $dst = Join-Path $to $rel
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    Move-Item -Force -LiteralPath $f.FullName $dst
  }
}

function Main {
  $Dir = [IO.Path]::GetFullPath($Dir)
  $prev = "$Dir.previous"
  $have = Installed $Dir
  if ($Rollback) {
    if (-not (Test-Path (Join-Path $prev 'VERSION'))) { throw "no previous version at $prev" }
    $tmp = "$Dir.rollback-tmp"
    MoveProgram $Dir $tmp
    MoveProgram $prev $Dir
    Remove-Item -Recurse -Force $prev
    Move-Item $tmp $prev
    Write-Host "rolled back from $have to $(Installed $Dir) (the newer one is now $prev)"
    return
  }
  if (Test-Path (Join-Path $Dir '.git')) { throw "$Dir is a git checkout: update it with git pull" }
  if ($Update -and -not $have) { throw "no Sensorloom install in $Dir to update (run without -Update to install)" }
  if (-not $have -and (Test-Path $Dir)) { throw "$Dir exists and is not a Sensorloom install; move it away or use -Dir" }

  $tmp = Join-Path ([IO.Path]::GetTempPath()) ('sl-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))   # short: Windows paths end at 260 characters
  New-Item -ItemType Directory $tmp | Out-Null
  try {
    if (-not $Zip) {
      $which = if ($Version) { "tags/$Version" } else { 'latest' }
      $rel = Invoke-RestMethod -UseBasicParsing "https://api.github.com/repos/$Repo/releases/$which"
      $asset = $rel.assets | Where-Object { $_.name -like '*windows-x86_64.zip' } | Select-Object -First 1
      if (-not $asset) { throw "release $($rel.tag_name) has no Windows bundle" }
      if ($have -eq $rel.tag_name.TrimStart('v')) { Write-Host "Sensorloom $have is installed in ${Dir}: up to date"; return }
      Say "Downloading Sensorloom $($rel.tag_name)"
      $Zip = Join-Path $tmp 'r.zip'
      Invoke-WebRequest -UseBasicParsing -OutFile $Zip $asset.browser_download_url
      Invoke-WebRequest -UseBasicParsing -OutFile "$Zip.sha256" "$($asset.browser_download_url).sha256"
      $want = ((Get-Content "$Zip.sha256" -TotalCount 1) -split '\s+')[0]
      if ((Get-FileHash $Zip -Algorithm SHA256).Hash -ne $want) { throw 'checksum mismatch: download damaged, nothing changed' }
    }
    Expand-Archive $Zip (Join-Path $tmp 'x')
    $src = (Get-ChildItem (Join-Path $tmp 'x') -Directory | Select-Object -First 1).FullName
    if (-not (Test-Path (Join-Path $src 'bin/loom-studio.exe'))) { throw 'the bundle has no bin\loom-studio.exe' }
    $new = Installed $src
    if ($have) {
      Say "Updating $have -> $new in $Dir"
      if (Test-Path $prev) { Remove-Item -Recurse -Force $prev }
      MoveProgram $Dir $prev
    } else {
      Say "Installing Sensorloom $new in $Dir"
    }
    MoveProgram $src $Dir
    New-Item -ItemType Directory -Force (Join-Path $Dir 'data/in'), (Join-Path $Dir 'data/out') | Out-Null
  } finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
  }

  if (-not $NoSetup) {
    $opts = $Setup
    $saved = Join-Path $Dir 'config/setup-options'
    if ($have -and (Test-Path $saved)) { $opts = "$(Get-Content $saved -Raw)".Trim() }
    Say "Setting up: setup.ps1 $opts"
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Dir 'setup.ps1')) + @($opts -split '\s+' | Where-Object { $_ })
    & powershell @a
    if ($LASTEXITCODE -ne 0) { Write-Host "setup.ps1 did not finish: run it again in $Dir (the app's Setup tab says what is missing)" }
  }
  if (-not $have -and -not $NoShortcut) {
    $lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Programs')) 'Sensorloom Studio.lnk'))
    $lnk.TargetPath = Join-Path $Dir 'bin\loom-studio.exe'
    $lnk.WorkingDirectory = $Dir
    $lnk.Save()
    Write-Host 'Sensorloom Studio is in the Start menu.'
  }
  Say "Sensorloom $new is ready in $Dir"
  if ($have) { Write-Host "The previous version ($have) is kept in $prev (scripts\install.ps1 -Rollback)." }
}

Main
