# ipc-bridge tests import TaskDialogIndirect, which requires Common Controls v6.
param(
    [string]$Deps = 'target\release\deps'
)

$ErrorActionPreference = 'Stop'
$sdkBin = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
$mt = Get-ChildItem -LiteralPath $sdkBin -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
    Sort-Object { [version]$_.Name } -Descending |
    ForEach-Object { Join-Path $_.FullName 'x64\mt.exe' } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
    Select-Object -First 1
if (-not $mt) { throw 'Windows SDK manifest tool not found' }

$tests = @(Get-ChildItem -LiteralPath $Deps -Filter 'ipc_bridge-*.exe' -File)
if ($tests.Count -eq 0) { throw "No ipc-bridge test executable in $Deps" }
$manifest = Join-Path $env:TEMP ('minutist-controls-' + [guid]::NewGuid().ToString('N') + '.manifest')
try {
    $xml = @'
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <dependency><dependentAssembly><assemblyIdentity type="win32" name="Microsoft.Windows.Common-Controls" version="6.0.0.0" processorArchitecture="*" publicKeyToken="6595b64144ccf1df" language="*"/></dependentAssembly></dependency>
</assembly>
'@
    [System.IO.File]::WriteAllText($manifest, $xml, [System.Text.UTF8Encoding]::new($false))
    foreach ($test in $tests) {
        & $mt -nologo -manifest $manifest "-outputresource:$($test.FullName);#1"
        if ($LASTEXITCODE -ne 0) { throw "Could not embed manifest in $($test.FullName)" }
    }
} finally {
    Remove-Item -LiteralPath $manifest -Force -ErrorAction SilentlyContinue
}
