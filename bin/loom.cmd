@echo off
rem bin\loom on Windows: runs loom-cli, from a release (next to this file) or built in a git checkout.
setlocal
if exist "%~dp0loom-cli.exe" (
  "%~dp0loom-cli.exe" %*
  exit /b
)
set "CLI=%~dp0..\app\target\release\loom-cli.exe"
where cargo >nul 2>nul && cargo build --release --locked -q -p loom-cli -p loom-raster --manifest-path "%~dp0..\app\Cargo.toml" 1>&2
if not exist "%CLI%" (
  echo loom: the runner is not built yet: install Rust ^(rustup.rs^), or use a Sensorloom release 1>&2
  exit /b 2
)
"%CLI%" %*
