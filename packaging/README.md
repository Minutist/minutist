# Deploying the Minutist headless sync hub

`minutist-hub` is the headless server daemon (planning issue 0020): a user-owned,
always-on peer that two sometimes-online devices converge through, without leaning
on the relay's deferred store-and-forward inbox. It pairs into your device mesh
like a desktop and holds meeting plaintext — but on hardware you own, so it stays
within the same trust boundary as your desktop. It is **not** the hosted relay
(which only ever brokers ciphertext).

Sign the hub in to your Minutist account — the same device-code flow desktop's
Connection pane uses. It prints a URL (and a code, if the URL doesn't already
carry one); approve it in a browser signed in to the account:

```
minutist-hub --data-dir <dir> login
```

Every device signed in to that account, including this hub, then discovers and
syncs with each other automatically — no separate per-device pairing step. The
daemon reads the credential once at startup, so **restart the hub after
signing in** (or after re-running `login` for any reason) — see each
platform's section below for the exact restart command.

Signing in is all the relay needs too: the hub presents the stored credential
as its relay token. `MINUTIST_SYNC_TOKEN` (or `--relay-token`) is only an
override, used instead of the credential when set.

`minutist-hub --data-dir <dir> status` reports, among other things,
`relay_reachable` and `account_access` (`ok`, `unauthorised`, `unreachable`, or
`null` when not signed in).

## Linux — container (Docker / Podman)

Build the image (context is the repo root; the Dockerfile-specific ignore keeps
it small):

```sh
DOCKER_BUILDKIT=1 docker build -f packaging/Dockerfile -t minutist-hub:latest .
```

Run it always-on. `--network host` keeps iroh's QUIC socket and relay path
simple; the data volume preserves the device identity across restarts:

```sh
docker run -d --name minutist-hub --restart unless-stopped --network host \
  -v minutist-hub-data:/var/lib/minutist-hub \
  minutist-hub:latest

# sign in, then restart so the daemon picks up the credential:
docker exec -it minutist-hub minutist-hub --data-dir /var/lib/minutist-hub login
docker restart minutist-hub
```

To deploy to a host that has Docker but no Rust toolchain, build on a build host
and ship the image: `docker save minutist-hub:latest | ssh HOST docker load`.

## Linux — bare metal (systemd)

Extract a glibc-compatible binary from the builder stage (matches an LTS host),
then install the unit:

```sh
DOCKER_BUILDKIT=1 docker build -f packaging/Dockerfile --target builder -t minutist-hub-builder .
id=$(docker create minutist-hub-builder)
docker cp "$id:/src/target/release/minutist-hub" ./minutist-hub
docker rm "$id"

sudo useradd --system --no-create-home --shell /usr/sbin/nologin minutist-hub
sudo install -m 0755 minutist-hub /usr/local/bin/minutist-hub
sudo install -m 0644 packaging/minutist-hub.service /etc/systemd/system/minutist-hub.service
sudo systemctl daemon-reload && sudo systemctl enable --now minutist-hub

# sign in as the fixed service user (so the credential is owned by the same
# user the running daemon reads it as), then restart:
sudo -u minutist-hub minutist-hub --data-dir /var/lib/minutist-hub login
sudo systemctl restart minutist-hub
```

The unit runs as the fixed `minutist-hub` system user (created above) with a
managed `StateDirectory` (`/var/lib/minutist-hub`, created on first start).
systemd sends `SIGTERM` on stop; the daemon drains within a bounded grace
window and exits. A bare host also needs `ca-certificates` and (if the binary
linked libopus dynamically) `libopus0`.

To override the relay token, put it in the unit's optional environment file and
restart:

```sh
sudo install -d -m 0700 /etc/minutist-hub
printf 'MINUTIST_SYNC_TOKEN=%s\n' "<relay token>" | sudo tee /etc/minutist-hub/minutist-hub.env >/dev/null
sudo chmod 0600 /etc/minutist-hub/minutist-hub.env
sudo systemctl restart minutist-hub
```

## Windows (service via WinSW)

The daemon has no Windows-specific code; `packaging/windows/install-service.ps1`
registers it as a real Windows service through [WinSW](https://github.com/winsw/winsw)
(the SCM wrapper). From an elevated PowerShell:

```powershell
packaging\windows\install-service.ps1 -BinaryPath C:\path\to\minutist-hub.exe
```

It stages the binary + WinSW under `%ProgramFiles%\minutist-hub`, locks the
data dir (`%ProgramData%\minutist-hub`, which will hold the account
credential once signed in) and the service config down to
SYSTEM/Administrators, and starts the service. Pass `-RelayToken <relay token>`
only to override the relay token; it is stored in the service config. On stop
WinSW sends Ctrl+C and the daemon drains gracefully. Remove with
`uninstall-service.ps1` (`-PurgeData` also deletes the data dir).

Sign in (from an elevated PowerShell, so the write to the locked-down data
dir succeeds), then restart the service so the daemon picks up the
credential:

```powershell
& 'C:\Program Files\minutist-hub\minutist-hub.exe' --data-dir 'C:\ProgramData\minutist-hub' login
Restart-Service minutist-hub
```

> Build `minutist-hub.exe` from the Windows build pipeline (the same MSVC
> toolchain used for the desktop app); the service scripts are verified on a
> Windows host, not in CI.

## GPU processing node (post-launch)

These instructions cover the **sync-hub** role only. The GPU processing node —
where the hub runs the ASR / diarize / summarise pipeline for meetings captured
on GPU-less devices — is a separate, post-launch capability of the same binary
and will document its own GPU-runtime requirements (Vulkan/CUDA, driver, model
cache) when it lands.
