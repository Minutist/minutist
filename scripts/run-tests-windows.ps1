# scripts/run-tests-windows.ps1
#
# Build and run cargo tests on native Windows (MSVC), with the model env vars
# pointed at the staged transcribe.cpp GGUFs so the #[ignore]'d gated tests run.
#
# -AsrPurpose cohere_nano (default) sets `MINUTIST_TC_COHERE_NANO_PATH`, read by
# the orchestrator and ipc-bridge tests. cohere_full sets
# `MINUTIST_TC_COHERE_PATH`, `MINUTIST_TC_LID_PATH` and
# `MINUTIST_TC_ULTRA_PATH`, read by the asr-transcribe-cpp routed tests.
#
# Source is robocopy-mirrored from the WSL repo to the Windows build directory
# so cargo doesn't fight UNC + target/ lockfile races.
#
# Usage (from WSL):
#   powershell.exe -NoProfile -ExecutionPolicy Bypass `
#     -File "$(wslpath -w scripts/run-tests-windows.ps1)" `
#     -Package asr-transcribe-cpp -AsrPurpose cohere_full -Ignored
#
#   powershell.exe ... -Package orchestrator -Features test-source -Ignored
#
#   # Override source/build dirs for a non-default layout:
#   powershell.exe ... -WslSrc '\\wsl.localhost\Arch\repo' -BuildDir 'C:\dev\minutist'
#
# Toolchain: Rust on PATH, VS Build Tools 2022 (MSVC), LLVM (libclang for
# bindgen). Vulkan SDK is only needed when the build enables a vulkan feature
# (Phase 7); the default CPU build does not require it.

param(
    [Parameter(Mandatory)]
    [string]$Package,

    [string]$Features = '',

    [switch]$Ignored,

    [switch]$Release,

    [switch]$SyncOnly,

    # UNC path to the WSL checkout as seen from Windows.
    [string]$WslSrc   = '\\wsl.localhost\Ubuntu\home\anl\meeting-app',

    # Windows-side mirror directory; cargo builds here.
    [string]$BuildDir = 'C:\Users\anl\meeting-app',

    # Override for an externally staged model of the selected -AsrPurpose.
    # Otherwise use the catalogue cache.
    [string]$AsrModelPath = '',

    [ValidateSet('cohere_nano', 'cohere_full')]
    [string]$AsrPurpose = 'cohere_nano'
)

$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Toolchain + model paths
# ---------------------------------------------------------------------------
$env:LIBCLANG_PATH = 'C:\Program Files\LLVM\bin'
. "$PSScriptRoot\lib\vulkan-env.ps1"

$catalogue = Get-Content "$PSScriptRoot\..\resources\models.json" -Raw | ConvertFrom-Json

function Get-CachedWeights([string]$Purpose) {
    $model = @($catalogue.models | Where-Object { $_.purpose -eq $Purpose })
    if ($model.Count -ne 1 -or $model[0].runtime.format -ne 'transcribe_gguf') {
        throw "Catalogue must declare one transcribe.cpp model for $Purpose"
    }
    Join-Path "$env:APPDATA\ai.minutist\models\asr\$($model[0].id)" $model[0].runtime.weights
}

if (-not $AsrModelPath) { $AsrModelPath = Get-CachedWeights $AsrPurpose }
$modelEnv = if ($AsrPurpose -eq 'cohere_nano') {
    [ordered]@{ MINUTIST_TC_COHERE_NANO_PATH = $AsrModelPath }
} else {
    [ordered]@{
        MINUTIST_TC_COHERE_PATH = $AsrModelPath
        MINUTIST_TC_LID_PATH    = Get-CachedWeights 'voxlingua107'
        MINUTIST_TC_ULTRA_PATH  = Get-CachedWeights 'parakeet_ultra'
    }
}
foreach ($entry in $modelEnv.GetEnumerator()) {
    if (-not (Test-Path $entry.Value)) {
        throw "Model file not found: $($entry.Value)"
    }
    Set-Item "env:$($entry.Key)" $entry.Value
}

# ---------------------------------------------------------------------------
# Sync WSL source to Windows
# ---------------------------------------------------------------------------
$src   = $WslSrc
$build = $BuildDir

Set-Location (Split-Path $build -Parent)
Write-Host "==> Syncing $src -> $build"
# Exclude heavy/transient dirs. `/XD <name>` matches that dir name at ANY
# depth, so nested `target` and `node_modules` are all skipped. node_modules
# is thousands of files and murders the 9P/UNC copy if not excluded.
$rcArgs = @($src, $build, '/MIR',
    '/XD', 'target', '.git', '.claude', 'node_modules', 'dist',
    '/NFL', '/NDL', '/NP', '/NJH', '/NJS', '/R:1', '/W:1')
$null = & robocopy.exe @rcArgs
if ($LASTEXITCODE -ge 8) { throw "robocopy failed (exit $LASTEXITCODE)" }

if ($SyncOnly) { Write-Host "==> SyncOnly; done."; return }

# ---------------------------------------------------------------------------
# MSVC environment
# ---------------------------------------------------------------------------
$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found at $vswhere" }
$vsPath = & $vswhere -latest -products * -property installationPath
if (-not $vsPath) {
    $fallback = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
    if (Test-Path $fallback) { $vsPath = $fallback } else { throw "no VS install" }
}
Write-Host "==> MSVC env from $vsPath"
$null = & "$vsPath\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -SkipAutomaticLocation

Set-Location $build

# ---------------------------------------------------------------------------
# summariser external-ollama feature build (FR-29)
# ---------------------------------------------------------------------------
# The `external-ollama` dispatcher is off by default, so a plain
# `cargo test -p summariser` never COMPILES it and its unit tests never run.
# When testing the summariser, also run the feature build so the ollama
# URL/serde/status-mapping tests are exercised in the gated suite. These are
# fast, non-#[ignore]'d, no-live-server tests, so they always run (no
# `--ignored` / `--test-threads=1` gating needed). Tracked separately so its
# exit code folds into the final result.
$ollamaCode = 0
if ($Package -eq 'summariser') {
    $ollamaArgs = @('test', '-p', 'summariser', '--features', 'external-ollama')
    if ($Release) { $ollamaArgs += '--release' }
    $ollamaArgs += @('--', '--nocapture')
    Write-Host ("==> cargo " + ($ollamaArgs -join ' '))
    $ErrorActionPreference = 'Continue'
    & cargo @ollamaArgs 2>&1
    $ollamaCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Host "==> summariser external-ollama test exit $ollamaCode"
}

# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------
$cargoArgs = @('test', '-p', $Package)
if ($Release) { $cargoArgs += '--release' }
if ($Features) { $cargoArgs += @('--features', $Features) }
$cargoArgs += '--'
if ($Ignored) { $cargoArgs += '--ignored' }
# Gated model tests each load a full ASR GGUF and a compute buffer. Cargo's
# default parallel test execution can co-reside model tests and exhaust the CPU
# backend's allocator. Force serial.
$cargoArgs += @('--nocapture', '--test-threads=1')

Write-Host ("==> cargo " + ($cargoArgs -join ' '))
foreach ($name in $modelEnv.Keys) { Write-Host "==> $name = $($modelEnv[$name])" }
# cargo writes progress to stderr; with ErrorActionPreference=Stop PowerShell
# treats the first stderr line as a terminating NativeCommandError and aborts
# the build. Drop to Continue for the cargo invocation and gate on the exit
# code instead. Redirect stderr→stdout so everything is captured in order.
$ErrorActionPreference = 'Continue'
& cargo @cargoArgs 2>&1
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Write-Host "==> cargo test exit $code"
# Fold in the summariser external-ollama feature run: fail if either run failed.
if ($code -eq 0 -and $ollamaCode -ne 0) { $code = $ollamaCode }
exit $code
