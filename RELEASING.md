# Releasing Minutist

## Internal releases: keep a known-good meeting app

Keep an internally released copy available for actual meetings, separate from
the development build. This is a local promotion process, not a public release:
no version bump, public tag, or GitHub upload is needed.

### Locations and rules

- Development output: `C:\Users\anl\meeting-app\dist-windows\minutist-vulkan`
  (or `minutist` for a CPU build). Treat this as disposable.
- Internal releases: `%USERPROFILE%\Minutist-internal\<date>-<commit>-<backend>`.
  Keep these outside the source tree, Windows build mirror, and Cargo cache.
  Never build into or overwrite a released directory.
- A desktop shortcut named **Minutist (internal release)** points to the
  approved release's executable or required launcher. Keep the previous approved
  directory and launcher available for rollback.
- Do not build, stop, or relaunch Minutist during a meeting. The current
  `scripts/build-windows-app.ps1` forcibly stops **all** Minutist processes,
  including copies launched outside the build directory.

### Promote a release

1. **Preserve the working copy first.** Before another development build,
   copy its entire portable directory into a new internal-release directory.
   Include all DLLs, `_up_` resources, and any launcher, not just `minutist.exe`.
   The current known-good starting point is
   `C:\Users\anl\meeting-app\dist-windows\minutist-meeting-cpu`; use its
   `Launch-CPU.cmd`, which disables Vulkan for that process. Do not replace it
   with the newer Vulkan candidate until that candidate passes the checks below.

2. **Build the candidate when the app is not in use.** From WSL:

   ```sh
   npm --prefix ui run build
   make windows-build-vulkan
   ```

   Use `make windows-build` for a CPU build. Prefer committed source; if an
   emergency build includes uncommitted changes, record them rather than
   treating the title-bar commit as a complete build identity.

3. **Copy and check the exact candidate to be released.** Copy the complete
   staged portable directory to a new dated internal-release directory, then
   launch from that copy with any required launcher. Check native startup and
   model loading, record a short test meeting, confirm a transcript appears,
   stop recording, generate a summary, and restart to confirm the meeting and
   notes persist. A successful compilation or a window appearing is not enough.
   Record the date, source commit/dirty changes, backend/launcher, checks passed,
   and known restrictions in a small `RELEASE.txt` beside the executable.

4. **Promote only after those checks pass.** Point the desktop shortcut at the
   tested copy and set its working directory to that release directory. Leave
   the previous approved release untouched. Failed candidates stay development
   builds and must not replace the meeting shortcut.

### Use and rollback

Use the internal-release shortcut for meetings, not the development output.
If a new release fails, close it and launch the previous approved copy using its
recorded launcher, then point the shortcut back. No checkout or rebuild is
needed. Do not delete the only known-good release.

Portable copies still share `%APPDATA%\ai.minutist` settings and meeting data;
separate binaries do not isolate that data. With Minutist closed, back up that
directory before testing changes to storage formats or migrations. If rollback
needs the matching backup, preserve the newer data before restoring it.

## Local Windows Artifact Signing

Signing is opt-in for the local portable build and does not approve it as an
internal release. Follow the meeting and promotion precautions above; in
particular, the build script stops all Minutist processes. Do not sign an
approved release in place.

On Windows, install the x64 Windows SDK SignTool, the .NET 8 runtime, Azure CLI,
and `Microsoft.ArtifactSigning.Client` version `1.0.151`. For example, use
`nuget install Microsoft.ArtifactSigning.Client -Version 1.0.151 -OutputDirectory C:\tools`
and set `ARTIFACT_SIGNING_DLIB_PATH` to the package's
`bin\x64\Azure.CodeSigning.Dlib.dll`. The script otherwise looks for that
version in `%USERPROFILE%\.nuget\packages`. It discovers the newest x64
Windows SDK SignTool, or accepts its full path in `SIGNTOOL_PATH`.

Log in with `az login` using an identity authorized for the `alelec` signing
account and certificate profile, and select the appropriate subscription with
`az account set --subscription <subscription-id>`. The client uses
AzureCliCredential, so `az.cmd` must be on the Windows process PATH. For
nonstandard installations, set the tool paths before signing, for example:

```powershell
$env:SIGNTOOL_PATH = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\signtool.exe'
$env:ARTIFACT_SIGNING_DLIB_PATH = 'C:\tools\Microsoft.ArtifactSigning.Client.1.0.151\bin\x64\Azure.CodeSigning.Dlib.dll'
```

From that Windows shell, run `scripts\build-windows-app.ps1 -Sign` (add
`-Features vulkan` for Vulkan and supply `-WslSrc` / `-BuildDir` as needed).
It signs the staged `dist-windows` executable, not the Cargo build output,
before creating the zip. Without `-Sign`, the portable build remains unsigned.
To sign another disposable file, use `scripts\sign-windows.ps1 -Path <file>`.
The script signs a temporary copy using account/profile `alelec` at
`https://cus.codesigning.azure.net`, requests an RFC 3161 timestamp, and
replaces the file only after signature and timestamp verification succeeds.

## Version single source of truth

The release version lives in one place: `Cargo.toml` (the workspace root),
`[workspace.package] version = "..."`. The `src-tauri/Cargo.toml` inherits
it via `version.workspace = true`. `tauri.conf.json` is set to
`"version": null` in the repo so local/dev builds don't need a second edit —
Tauri's own codegen falls back to the Cargo crate version. Every
`release.yml` job's first step (`.github/actions/resolve-app-version`) reads
that Cargo.toml version, **fails the build** if it doesn't match the pushed
tag, then patches its checkout's `tauri.conf.json` to the real version string
(never committed back). That patch is what makes the Windows EXE's
VERSIONINFO resource and the MSIX manifest's `Package/Identity/Version`
agree with the tag — both read `tauri.conf.json` directly and, unlike
Tauri's own codegen, do not know the `null`-means-"use Cargo.toml" convention
(a `null` there silently produced an unset EXE version resource and a
hardcoded MSIX version of `1.0.0.0` on every prior release).

## Release steps

Run the **release-prep** workflow on `main` with the new version. It updates
the workspace version and lockfile, runs build and test CI for that exact
commit, then tags and dispatches the release only if both pass. If a check
fails, dispatch a new release-prep run with the same version after fixing the
problem; don't use GitHub's Re-run button for the old run.

For a manual release, confirm build and test CI passed for the exact commit
before pushing its tag:

1. **Bump the version** in `Cargo.toml` (workspace root), e.g. `0.1.0`:

   ```toml
   [workspace.package]
   version = "0.1.0"
   ```

   Run `cargo check` to refresh `Cargo.lock`.

2. **Commit the bump**:

   ```sh
   git add Cargo.toml Cargo.lock
   git commit -m "chore: bump version to 0.1.0"
   ```

3. **Push a `v*` tag** to trigger `release.yml`:

   ```sh
   git tag v0.1.0
   git push origin main v0.1.0
   ```

4. **GitHub Actions** (`release.yml`) creates a draft release and builds the
   Linux and macOS bundles. Approve the `windows-signing` environment to start
   the Windows Vulkan build independently of those jobs. It uses GitHub OIDC
   and Azure Artifact Signing, verifies the MSI and its executable, and saves
   the verified installer as a workflow artifact before publishing it.
   Windows signing or verification failure stops the Windows upload.
   Apple signing still depends on its configured credentials.

5. **Review and publish** the draft Release on GitHub.

## What `release.yml` produces

| Platform | Artifacts |
|---|---|
| Linux | `.deb`, `.AppImage`, `.rpm` |
| Windows | Authenticode-signed `.msi` |
| macOS | `.dmg`, `.app.tar.gz` |

Updater `.sig` files and `latest.json` require updater activation below.
The current configuration has updater artifacts disabled.

Microsoft Store packaging is separate and optional. The manually triggered
`store-msix.yml` workflow builds an unsigned `.msixbundle` as a workflow
artifact; the Store re-signs it during certification. It does not gate the
normal release or attach its output to the Release page.

## Microsoft Store submission

1. Run the **store-msix** workflow against the release tag, then download
   `minutist-windows-msix` from that run's artifacts.
2. In Partner Center, open the app's submission, upload the `.msixbundle`
   under Packages.
3. Partner Center validates the package's declared `Package/Identity/Name`,
   `Package/Identity/Publisher`, and `PublisherDisplayName`
   (`src-tauri/gen/windows/bundle.config.json`) against the reservation, and
   its `Package/Identity/Version` (from the tag, per above) against the
   previous submission — the version must strictly increase between
   submissions, so a re-submission needs a new tag even for a trivial fix.
4. Microsoft re-signs the package at certification; no local code-signing
   secret is needed for this artifact.

## Updater activation (one-time, maintainer only)

Until a signing keypair is configured, the in-app updater is an
intentional no-op: `tauri.conf.json` has `"pubkey": ""`, which causes the
Tauri updater plugin's `check()` to fail immediately (the guard logs and
skips — no crash, no update prompt).

To activate the updater for a real release:

1. **Generate a keypair** (run once; store the private key offline):

   ```sh
   cargo tauri signer generate
   ```

   This prints a private key (base64) and the corresponding public key.

2. **Store the private key** in the GitHub repository secrets:

   | Secret | Value |
   |---|---|
   | `TAURI_SIGNING_PRIVATE_KEY` | The base64 private key string |
   | `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` | The passphrase (or empty string if none) |

   **Never commit the private key to the repository.**

3. **Paste the public key** into `tauri.conf.json`:

   ```json
   "plugins": {
     "updater": {
       "endpoints": [
         "https://github.com/Minutist/minutist/releases/latest/download/latest.json"
       ],
       "pubkey": "<paste-public-key-here>"
     }
   }
   ```

   In the same commit, set `bundle.createUpdaterArtifacts` to `true` in
   `tauri.conf.json`. It is `false` until activation because with it on
   the bundler hard-requires `TAURI_SIGNING_PRIVATE_KEY` at build time —
   CI builds would fail on every push while the keypair does not exist.

   Commit this change. The updater becomes live on the next release tag.

From that point on `release.yml` signs every bundle with
`TAURI_SIGNING_PRIVATE_KEY`, appends `.sig` files, and `latest.json`
carries the correct signatures. Running instances verify the bundle
against the committed public key before applying.

## Update endpoint

```
https://github.com/Minutist/minutist/releases/latest/download/latest.json
```

The repository is currently private. The no-op pubkey guard covers this:
even if the endpoint 404s or returns an unsigned manifest, the updater
check fails silently (logs at INFO level, never crashes). Activate per
the steps above once the repo is public and a keypair is in place.

## Fallback manifest (off-CI)

`scripts/generate-update-manifest.py` generates a `latest.json` manually
from a local bundle directory. Use this only when testing the updater
flow outside CI.
