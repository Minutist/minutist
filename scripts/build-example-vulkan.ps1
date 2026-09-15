<#
Build a crate EXAMPLE binary (not the app) against the Vulkan backend in
the Windows mirror, reusing the app build's MSVC/Ninja/target-dir setup.

Used for model bake-offs and ASR probes: the CPU path in WSL is far slower than
the shipped backend, and some behaviour (repetition loops, OOM) only appears on
the GPU, so numbers have to come from the same backend the app ships with.

    powershell.exe -File scripts\build-example-vulkan.ps1 -Example sumcheck
    powershell.exe -File scripts\build-example-vulkan.ps1 -Package asr-runtime -Example length_probe
#>
[CmdletBinding()]
param(
    [string]$Example = 'sumcheck',
    [string]$Package = 'summariser',
    [string]$BuildDir = 'C:\Users\anl\meeting-app',
    [string]$TargetDir = 'C:\mt'
)
$ErrorActionPreference = 'Stop'

$env:VULKAN_SDK = 'C:\VulkanSDK\1.4.341.1'
$env:PATH      += ";$env:VULKAN_SDK\Bin"
$env:LIB       += ";$env:VULKAN_SDK\Lib"

$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = & $vswhere -latest -products * -property installationPath
$null = & "$vsPath\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -SkipAutomaticLocation
$env:PATH = (($env:PATH -split ';') | Where-Object { $_ -ne '' } | Select-Object -Unique) -join ';'

$env:CARGO_TARGET_DIR = $TargetDir
$env:CMAKE_GENERATOR = 'Ninja'
Set-Location $BuildDir

$cargoArgs = @('build', '--release', '-p', $Package, '--example', $Example, '--features', 'vulkan')
Write-Host ("==> cargo " + ($cargoArgs -join ' '))
$ErrorActionPreference = 'Continue'
& cargo @cargoArgs 2>&1
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($code -ne 0) { exit $code }

$exe = "$TargetDir\release\examples\$Example.exe"
if (-not (Test-Path $exe)) { throw "build succeeded but $exe is missing" }
Write-Host "==> Built: $exe"
