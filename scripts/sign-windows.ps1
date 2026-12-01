# Sign a copy first, replacing the requested file only after verification.
param(
    [Parameter(Mandatory = $true)]
    [string]$Path
)

$ErrorActionPreference = 'Stop'
$target = (Resolve-Path -LiteralPath $Path).ProviderPath
if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
    throw "Signing target is not a file: $Path"
}

# Explicit paths allow CI or machines with nonstandard installations to select
# the tools; otherwise use the latest installed x64 Windows SDK and NuGet client.
$signTool = $env:SIGNTOOL_PATH
if (-not $signTool) {
    $sdkBin = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    if (Test-Path -LiteralPath $sdkBin) {
        $signTool = Get-ChildItem -LiteralPath $sdkBin -Directory |
            Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
            Sort-Object { [version]$_.Name } -Descending |
            ForEach-Object { Join-Path $_.FullName 'x64\signtool.exe' } |
            Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
            Select-Object -First 1
    }
    if (-not $signTool) {
        $command = Get-Command signtool.exe -ErrorAction SilentlyContinue
        if ($command) { $signTool = $command.Source }
    }
}
if (-not $signTool -or -not (Test-Path -LiteralPath $signTool -PathType Leaf)) {
    throw 'SignTool not found. Install the Windows SDK or set SIGNTOOL_PATH to signtool.exe.'
}

$dlib = $env:ARTIFACT_SIGNING_DLIB_PATH
if (-not $dlib) {
    $dlib = Join-Path $env:USERPROFILE '.nuget\packages\microsoft.artifactsigning.client\1.0.151\bin\x64\Azure.CodeSigning.Dlib.dll'
}
if (-not (Test-Path -LiteralPath $dlib -PathType Leaf)) {
    throw 'Artifact Signing client dlib not found. Install Microsoft.ArtifactSigning.Client 1.0.151 or set ARTIFACT_SIGNING_DLIB_PATH.'
}

$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('minutist-sign-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempDir | Out-Null
try {
    $copy = Join-Path $tempDir ([System.IO.Path]::GetFileName($target))
    $metadata = Join-Path $tempDir 'metadata.json'
    Copy-Item -LiteralPath $target -Destination $copy
    $config = @{
        Endpoint = 'https://cus.codesigning.azure.net'
        CodeSigningAccountName = 'alelec'
        CertificateProfileName = 'alelec'
        ExcludeCredentials = @('EnvironmentCredential', 'ManagedIdentityCredential', 'SharedTokenCacheCredential', 'VisualStudioCredential', 'VisualStudioCodeCredential', 'AzurePowerShellCredential', 'AzureDeveloperCliCredential', 'InteractiveBrowserCredential', 'WorkloadIdentityCredential')
    } | ConvertTo-Json
    [System.IO.File]::WriteAllText($metadata, $config, (New-Object System.Text.UTF8Encoding $false))

    & $signTool sign /v /fd SHA256 /tr 'http://timestamp.acs.microsoft.com' /td SHA256 /dlib $dlib /dmdf $metadata $copy
    if ($LASTEXITCODE -ne 0) { throw "SignTool sign failed (exit $LASTEXITCODE)." }
    & $signTool verify /pa /all /v /tw $copy
    if ($LASTEXITCODE -ne 0) { throw "SignTool verification failed (exit $LASTEXITCODE)." }
    $signature = Get-AuthenticodeSignature -LiteralPath $copy
    if ($signature.Status -ne 'Valid' -or -not $signature.TimeStamperCertificate) {
        throw "Signing verification failed: status $($signature.Status); timestamp certificate present: $([bool]$signature.TimeStamperCertificate)."
    }
    Copy-Item -LiteralPath $copy -Destination $target -Force
    Write-Host "Signed and timestamped: $target"
} finally {
    Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
}
