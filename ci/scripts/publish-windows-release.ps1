# Publish only after verifying every Windows release binary and updater artifact.
$ErrorActionPreference = 'Stop'

$version = $env:GITHUB_REF_NAME -replace '^v', ''
$root = Join-Path $env:GITHUB_WORKSPACE 'target\release'
$msi = @(Get-ChildItem -Path (Join-Path $root 'bundle\msi') -Filter "Minutist_${version}_x64_*.msi" -File)
$nsis = @(Get-ChildItem -Path (Join-Path $root 'bundle\nsis') -Filter "Minutist_${version}_x64-setup.exe" -File)
if ($msi.Count -ne 1 -or $nsis.Count -ne 1) {
    throw 'Expected exactly one current-version MSI and NSIS installer'
}

$installers = @($msi[0], $nsis[0])
foreach ($path in @($msi[0].FullName, $nsis[0].FullName)) {
    $signature = Get-AuthenticodeSignature -LiteralPath $path
    if ($signature.Status -ne 'Valid' -or $null -eq $signature.TimeStamperCertificate) {
        throw "Invalid or untimestamped Authenticode signature: $path ($($signature.Status))"
    }
    & $env:SIGNTOOL_PATH verify /pa /all /tw $path
    if ($LASTEXITCODE -ne 0) { throw "SignTool verification failed: $path" }
}

# Tauri patches/signs the EXE separately for each bundle and then restores the
# unbundled target EXE. Verify the actual payloads, not that restored file.
$extractRoot = Join-Path $env:RUNNER_TEMP ('minutist-payload-' + [guid]::NewGuid().ToString('N'))
$msiDir = Join-Path $extractRoot 'msi'
$nsisDir = Join-Path $extractRoot 'nsis'
New-Item -ItemType Directory -Path $msiDir, $nsisDir -Force | Out-Null
$msiexec = Start-Process -FilePath msiexec.exe -Wait -PassThru -ArgumentList @(
    '/a', "`"$($msi[0].FullName)`"", '/qn', "TARGETDIR=`"$msiDir`""
)
if ($msiexec.ExitCode -ne 0) { throw "MSI extraction failed: $($msiexec.ExitCode)" }
$sevenZip = Join-Path $env:ProgramFiles '7-Zip\7z.exe'
if (-not (Test-Path -LiteralPath $sevenZip -PathType Leaf)) { throw '7-Zip not found' }
& $sevenZip x -y "-o$nsisDir" $nsis[0].FullName
if ($LASTEXITCODE -ne 0) { throw 'NSIS extraction failed' }
foreach ($directory in @($msiDir, $nsisDir)) {
    $payload = @(Get-ChildItem -LiteralPath $directory -Recurse -File -Filter 'minutist.exe')
    if ($payload.Count -ne 1) { throw "Expected one application executable in $directory" }
    $signature = Get-AuthenticodeSignature -LiteralPath $payload[0].FullName
    if ($signature.Status -ne 'Valid' -or $null -eq $signature.TimeStamperCertificate) {
        throw "Invalid or untimestamped executable in $directory ($($signature.Status))"
    }
    & $env:SIGNTOOL_PATH verify /pa /all /tw $payload[0].FullName
    if ($LASTEXITCODE -ne 0) { throw "Executable verification failed in $directory" }
}

$updater = (Get-Content -LiteralPath (Join-Path $env:GITHUB_WORKSPACE 'src-tauri\tauri.conf.json') -Raw | ConvertFrom-Json).bundle.createUpdaterArtifacts
$assets = @($msi[0].FullName, $nsis[0].FullName)
$updaterFiles = @{}
if ($updater) {
    foreach ($installer in $installers) {
        $updaterFile = $installer.FullName
        if ($updater -is [string] -and $updater -eq 'v1Compatible') {
            $updaterFile = if ($installer.Extension -eq '.msi') {
                "$($installer.FullName).zip"
            } else {
                [IO.Path]::ChangeExtension($installer.FullName, '.nsis.zip')
            }
            if (-not (Test-Path -LiteralPath $updaterFile -PathType Leaf)) {
                throw "Missing updater archive: $updaterFile"
            }
            $extractDir = Join-Path $env:RUNNER_TEMP ([guid]::NewGuid().ToString())
            Expand-Archive -LiteralPath $updaterFile -DestinationPath $extractDir
            $embedded = @(Get-ChildItem -LiteralPath $extractDir -Recurse -File | Where-Object Extension -eq $installer.Extension)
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
        $updaterFiles[$installer.Extension] = $updaterFile
    }
}

# Other platform jobs finish before this job, so their latest.json cannot race
# with this merge. Check release metadata and prepare the manifest before upload.
$releaseJson = gh api "repos/$env:GITHUB_REPOSITORY/releases/tags/$env:GITHUB_REF_NAME"
if ($LASTEXITCODE -ne 0) { throw 'Could not read the draft release' }
$release = $releaseJson | ConvertFrom-Json -AsHashtable
if (-not $release.draft) { throw 'Refusing to upload to a non-draft release' }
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

foreach ($installer in $installers) {
    $kind = if ($installer.Extension -eq '.msi') { 'msi' } else { 'nsis' }
    $updaterFile = $updaterFiles[$installer.Extension]
    $entry = @{
        signature = Get-Content -LiteralPath "$updaterFile.sig" -Raw
        url = "https://github.com/$env:GITHUB_REPOSITORY/releases/download/$([Uri]::EscapeDataString($env:GITHUB_REF_NAME))/$([Uri]::EscapeDataString([IO.Path]::GetFileName($updaterFile)))"
    }
    $manifest.platforms["windows-x86_64-$kind"] = $entry
    # Match tauri-action's default preference for MSI when both are present.
    if ($kind -eq 'msi') { $manifest.platforms['windows-x86_64'] = $entry }
}
$manifest | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $manifestPath -Encoding utf8

gh release upload $env:GITHUB_REF_NAME @assets --repo $env:GITHUB_REPOSITORY --clobber
if ($LASTEXITCODE -ne 0) { throw 'Windows release asset upload failed' }
gh release upload $env:GITHUB_REF_NAME $manifestPath --repo $env:GITHUB_REPOSITORY --clobber
if ($LASTEXITCODE -ne 0) { throw 'Updater manifest upload failed' }
