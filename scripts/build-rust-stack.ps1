$ErrorActionPreference = 'Stop'

$root = 'D:\ReachyAI'
$rustDir = Join-Path $root 'rust'
$distDir = Join-Path $root 'dist'
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

New-Item -ItemType Directory -Path $distDir -Force | Out-Null

Push-Location $rustDir
try {
    & cargo build --release -p reachy-gateway -p reachy-control
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Copy-Item -LiteralPath (Join-Path $rustDir 'target\release\reachy-gateway.exe') `
    -Destination (Join-Path $distDir 'reachy-gateway.exe') -Force
Copy-Item -LiteralPath (Join-Path $rustDir 'target\release\reachy-control.exe') `
    -Destination (Join-Path $distDir 'ReachyAI-Control.exe') -Force

Write-Host "Built Rust gateway: $distDir\reachy-gateway.exe" -ForegroundColor Green
Write-Host "Built Tauri control: $distDir\ReachyAI-Control.exe" -ForegroundColor Green
