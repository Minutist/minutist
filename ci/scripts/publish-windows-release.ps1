# Verify on the signing runner, then publish the verified workflow artifact
# only after the other platform jobs have finished updating latest.json.
param(
    [switch]$VerifyOnly,
    [switch]$PublishOnly
)
$ErrorActionPreference = 'Stop'
if ($VerifyOnly -eq $PublishOnly) { throw 'Specify exactly one of -VerifyOnly or -PublishOnly' }

$version = $env:GITHUB_REF_NAME -replace '^v', ''
$root = Join-Path $env:GITHUB_WORKSPACE 'target\release'
$msi = @(Get-ChildItem -Path (Join-Path $root 'bundle\msi') -Filter "Minutist_${version}_x64_*.msi" -File)
if ($msi.Count -ne 1) {
    throw 'Expected exactly one current-version MSI installer'
}

$installer = $msi[0]
$path = $installer.FullName
if ($VerifyOnly) {
$signature = Get-AuthenticodeSignature -LiteralPath $path
if ($signature.Status -ne 'Valid' -or $null -eq $signature.TimeStamperCertificate) {
    throw "Invalid or untimestamped Authenticode signature: $path ($($signature.Status))"
}
& $env:SIGNTOOL_PATH verify /pa /all /tw $path
if ($LASTEXITCODE -ne 0) { throw "SignTool verification failed: $path" }

# Tauri restores the unbundled EXE after signing; verify the MSI payload.
$extractRoot = Join-Path $env:RUNNER_TEMP ('minutist-payload-' + [guid]::NewGuid().ToString('N'))
$msiDir = Join-Path $extractRoot 'msi'
New-Item -ItemType Directory -Path $msiDir -Force | Out-Null
$msiexec = Start-Process -FilePath msiexec.exe -Wait -PassThru -ArgumentList @(
    '/a', "`"$($msi[0].FullName)`"", '/qn', "TARGETDIR=`"$msiDir`""
)
if ($msiexec.ExitCode -ne 0) { throw "MSI extraction failed: $($msiexec.ExitCode)" }
$payload = @(Get-ChildItem -LiteralPath $msiDir -Recurse -File -Filter 'minutist.exe')
if ($payload.Count -ne 1) { throw "Expected one application executable in $msiDir" }
$signature = Get-AuthenticodeSignature -LiteralPath $payload[0].FullName
if ($signature.Status -ne 'Valid' -or $null -eq $signature.TimeStamperCertificate) {
    throw "Invalid or untimestamped executable in $msiDir ($($signature.Status))"
}
& $env:SIGNTOOL_PATH verify /pa /all /tw $payload[0].FullName
if ($LASTEXITCODE -ne 0) { throw "Executable verification failed in $msiDir" }

    # The loader resolves these next to the EXE. Match every DLL selected for
    # this bundle byte-for-byte against the build outputs, not just its name.
    $appDir = $payload[0].DirectoryName
    $dlls = @(Get-ChildItem -LiteralPath $root -Filter '*.dll' -File)
    foreach ($required in @('sherpa-onnx-c-api.dll', 'onnxruntime.dll')) {
        if (-not ($dlls.Name -contains $required)) { throw "Missing build DLL: $required" }
    }
    foreach ($dll in $dlls) {
        $installed = Join-Path $appDir $dll.Name
        if (-not (Test-Path -LiteralPath $installed -PathType Leaf) -or
            (Get-FileHash -LiteralPath $installed).Hash -ne (Get-FileHash -LiteralPath $dll.FullName).Hash) {
            throw "Missing or mismatched installer DLL: $($dll.Name)"
        }
    }
    $model = Join-Path $env:GITHUB_WORKSPACE 'resources\silero\silero_vad_v4.onnx'
    $installedModel = Join-Path $appDir '_up_\resources\silero\silero_vad_v4.onnx'
    if (-not (Test-Path -LiteralPath $installedModel -PathType Leaf) -or
        (Get-FileHash -LiteralPath $installedModel).Hash -ne (Get-FileHash -LiteralPath $model).Hash) {
        throw 'Missing or mismatched installer VAD model'
    }
}

$updater = (Get-Content -LiteralPath (Join-Path $env:GITHUB_WORKSPACE 'src-tauri\tauri.conf.json') -Raw | ConvertFrom-Json).bundle.createUpdaterArtifacts
$assets = @($installer.FullName)
$updaterFile = $installer.FullName
if ($updater) {
    if ($updater -is [string] -and $updater -eq 'v1Compatible') {
        $updaterFile = "$($installer.FullName).zip"
        if (-not (Test-Path -LiteralPath $updaterFile -PathType Leaf)) {
            throw "Missing updater archive: $updaterFile"
        }
        $extractDir = Join-Path $env:RUNNER_TEMP ([guid]::NewGuid().ToString())
        Expand-Archive -LiteralPath $updaterFile -DestinationPath $extractDir
        $embedded = @(Get-ChildItem -LiteralPath $extractDir -Recurse -File | Where-Object Extension -eq '.msi')
        if ($embedded.Count -ne 1 -or
            (Get-FileHash -LiteralPath $embedded[0].FullName).Hash -ne (Get-FileHash -LiteralPath $installer.FullName).Hash) {
            throw "Updater archive does not contain the verified installer: $updaterFile"
        }
        $assets += $updaterFile
    }
    $sig = "$updaterFile.sig"
    if (-not (Test-Path -LiteralPath $sig -PathType Leaf) -or
        [string]::IsNullOrWhiteSpace((Get-Content -LiteralPath $sig -Raw))) {
        throw "Missing or empty updater signature: $sig"
    }
    $assets += $sig
}
if ($VerifyOnly) { exit 0 }

# Both other platform jobs have finished before this merge, so their
# latest.json cannot race with it. gh release view resolves draft releases.
$releaseJson = gh release view $env:GITHUB_REF_NAME --repo $env:GITHUB_REPOSITORY --json isDraft,assets
if ($LASTEXITCODE -ne 0) { throw 'Could not read the draft release' }
$release = $releaseJson | ConvertFrom-Json -AsHashtable
if (-not $release.isDraft) { throw 'Refusing to upload to a non-draft release' }
if (-not $updater) {
    gh release upload $env:GITHUB_REF_NAME @assets --repo $env:GITHUB_REPOSITORY --clobber
    if ($LASTEXITCODE -ne 0) { throw 'Windows release asset upload failed' }
    exit 0
}
$manifestDir = Join-Path $env:RUNNER_TEMP 'windows-release-manifest'
New-Item -ItemType Directory -Path $manifestDir -Force | Out-Null
$manifestPath = Join-Path $manifestDir 'latest.json'
if (@($release.assets | Where-Object name -eq 'latest.json').Count -gt 0) {
    gh release download $env:GITHUB_REF_NAME --repo $env:GITHUB_REPOSITORY --pattern latest.json --dir $manifestDir --clobber
    if ($LASTEXITCODE -ne 0) { throw 'Could not download existing updater manifest' }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json -AsHashtable
    if ($manifest.version -ne $version -or $null -eq $manifest.platforms) {
        throw 'Existing updater manifest does not match this release'
    }
} else {
    $manifest = @{
        version = $version
        notes = ''
        pub_date = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
        platforms = @{}
    }
}

$entry = @{
    signature = Get-Content -LiteralPath "$updaterFile.sig" -Raw
    url = "https://github.com/$env:GITHUB_REPOSITORY/releases/download/$([Uri]::EscapeDataString($env:GITHUB_REF_NAME))/$([Uri]::EscapeDataString([IO.Path]::GetFileName($updaterFile)))"
}
$manifest.platforms['windows-x86_64-msi'] = $entry
$manifest.platforms['windows-x86_64'] = $entry
$manifest | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $manifestPath -Encoding utf8

gh release upload $env:GITHUB_REF_NAME @assets --repo $env:GITHUB_REPOSITORY --clobber
if ($LASTEXITCODE -ne 0) { throw 'Windows release asset upload failed' }
gh release upload $env:GITHUB_REF_NAME $manifestPath --repo $env:GITHUB_REPOSITORY --clobber
if ($LASTEXITCODE -ne 0) { throw 'Updater manifest upload failed' }
