# Verify on the signing runner, then publish the verified workflow artifact
# only after the other platform jobs have finished updating latest.json.
param(
    [switch]$VerifyOnly,
    [switch]$PublishOnly
)
$ErrorActionPreference = 'Stop'
if ($VerifyOnly -eq $PublishOnly) { throw 'Specify exactly one of -VerifyOnly or -PublishOnly' }

if (-not $env:SIGNTOOL_PATH) {
    $env:SIGNTOOL_PATH = "${env:ProgramFiles(x86)}\Windows Kits\10\bin\10.0.26100.0\x64\signtool.exe"
}
if (-not (Test-Path -LiteralPath $env:SIGNTOOL_PATH -PathType Leaf)) {
    throw 'Pinned Windows SDK SignTool is missing'
}
function Assert-SignedByPublisher([string]$File) {
    $signature = Get-AuthenticodeSignature -LiteralPath $File
    if ($signature.Status -ne 'Valid' -or $null -eq $signature.TimeStamperCertificate -or
        $null -eq $signature.SignerCertificate -or
        $signature.SignerCertificate.Subject -notmatch '(?:^|,)\s*CN=(?:"Andrew Leech"|Andrew Leech)(?:\s*,|$)') {
        throw "Invalid, untimestamped, or unexpected publisher signature: $File ($($signature.Status))"
    }
    & $env:SIGNTOOL_PATH verify /pa /all /tw $File
    if ($LASTEXITCODE -ne 0) { throw "SignTool verification failed: $File" }
}

$version = $env:GITHUB_REF_NAME -replace '^v', ''
$root = Join-Path $env:GITHUB_WORKSPACE 'target\release'
$msi = @(Get-ChildItem -Path (Join-Path $root 'bundle\msi') -Filter "Minutist_${version}_x64_*.msi" -File)
if ($msi.Count -ne 1) {
    throw 'Expected exactly one current-version MSI installer'
}

$installer = $msi[0]
$path = $installer.FullName
Assert-SignedByPublisher $path
if ($VerifyOnly) {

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
Assert-SignedByPublisher $payload[0].FullName

    # The loader resolves these next to the EXE. Match every DLL selected for
    # this bundle byte-for-byte against the build outputs, not just its name.
    $appDir = $payload[0].DirectoryName
    $dlls = @(Get-ChildItem -LiteralPath $root -Filter '*.dll' -File)
    foreach ($required in @('transcribe.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll',
            'ggml-vulkan.dll', 'sherpa-onnx-c-api.dll', 'sherpa-onnx-cxx-api.dll',
            'cargs.dll', 'onnxruntime.dll')) {
        if (-not ($dlls.Name -contains $required)) { throw "Missing build DLL: $required" }
    }
    foreach ($dll in $dlls) {
        $installed = Join-Path $appDir $dll.Name
        if (-not (Test-Path -LiteralPath $installed -PathType Leaf) -or
            (Get-FileHash -LiteralPath $installed).Hash -ne (Get-FileHash -LiteralPath $dll.FullName).Hash) {
            throw "Missing or mismatched installer DLL: $($dll.Name)"
        }
        if ($dll.Name -match '^(minutist_lib|transcribe|llama|ggml.*)\.dll$') {
            Assert-SignedByPublisher $installed
        }
    }

    # Inspect the complete installed EXE/DLL import graph, including delay
    # imports reported by dumpbin. Only OS/API-set and the GPU driver's Vulkan
    # loader may resolve outside the application directory.
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) { throw 'vswhere is missing' }
    $dumpbin = @(& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe' | Select-Object -First 1)
    if ($LASTEXITCODE -ne 0 -or $dumpbin.Count -ne 1) { throw 'MSVC dumpbin is missing' }
    $peFiles = @($payload[0].FullName) + @($dlls | ForEach-Object { Join-Path $appDir $_.Name })
    $verifiedSystemDlls = @{}
    foreach ($peFile in $peFiles) {
        $listing = @(& $dumpbin[0] /dependents $peFile)
        if ($LASTEXITCODE -ne 0) { throw "Could not inspect PE imports: $peFile" }
        $imports = @($listing | Where-Object { $_ -match '^\s+([A-Za-z0-9_.+-]+\.dll)\s*$' } |
            ForEach-Object { $_.Trim() })
        if ($imports.Count -eq 0) { throw "No PE imports found: $peFile" }
        foreach ($dependency in $imports) {
            if (Test-Path -LiteralPath (Join-Path $appDir $dependency) -PathType Leaf) { continue }
            if ($dependency -match '^(vcruntime140.*|msvcp140.*|concrt140|vcomp140)\.dll$') {
                throw "Missing app-local Visual C++ dependency $dependency required by $peFile"
            }
            if ($dependency -match '^(api-ms-win-|ext-ms-win-)' -or $dependency -ieq 'vulkan-1.dll') { continue }
            $systemDll = Join-Path $env:SystemRoot "System32\$dependency"
            if (-not $verifiedSystemDlls.ContainsKey($dependency)) {
                if (-not (Test-Path -LiteralPath $systemDll -PathType Leaf)) {
                    throw "Missing PE dependency $dependency required by $peFile"
                }
                $systemSignature = Get-AuthenticodeSignature -LiteralPath $systemDll
                if ($systemSignature.Status -ne 'Valid' -or $null -eq $systemSignature.SignerCertificate -or
                    $systemSignature.SignerCertificate.Subject -notmatch '(?:^|,)\s*CN=(?:"Microsoft Windows"|Microsoft Windows)(?:\s*,|$)') {
                    throw "External PE dependency is not signed as Windows OS: $systemDll"
                }
                $verifiedSystemDlls[$dependency] = $true
            }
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
