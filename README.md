# Minutist

Local-first desktop meeting-notes application. Records meetings,
transcribes them on-device, takes hand-typed notes alongside, summarises
with a local LLM. Cross-platform (Windows / macOS / Linux).

**Status:** in development. The full pipeline (record → transcribe → notes →
summarise → opt-in diarize), the live in-meeting assistant, translation,
image-attachment OCR, and cross-session voiceprints are implemented and have
been manually verified on the maintainer's own hardware. Native Windows/macOS/
Linux builds run. What remains: signed, published release builds for every
platform (see "Release status" below) and broader on-hardware validation
across more machines.

### Release status

Git tags up to the current version are internal development milestones, not
all of them published releases; check the
[Releases page](https://github.com/Minutist/minutist/releases) for what is
actually downloadable. Right now that is a Linux AppImage (x86_64), built by
`release.yml`; no code-signing secrets are configured yet, so it is
unsigned. Windows (x64, NSIS/MSI) and macOS (Apple Silicon, arm64, macOS 12+,
`.app`/DMG) release builds are still being brought up in CI; until a given
platform has a published asset, building from source (see "Development"
below) is the working install path for it. There is no ARM Linux or Intel
macOS build.

## Transcription models

Auto prefers Cohere Transcribe 2 Nano. Selecting a language that only Parakeet Ultra covers, such as Russian, selects Ultra. Cohere Full is optional. For automatic switching, download the selected Cohere model, Ultra and VoxLingua107. A manual language bypasses identification.

Installed Parakeet v3 GGUF models remain available for offline use. Qwen3-ASR is not supported and this version ignores its files. Keep both for rollback to v1.9.3. New downloads cover 30 languages and exclude Cantonese, Filipino, Hindi, Indonesian, Macedonian, Malay, Norwegian Bokmål, Persian, Thai and Turkish.

[Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) is Moondream’s post-trained version of [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). Handy Computer [converted and quantised the weights to Q8_0 GGUF](https://huggingface.co/handy-computer/parakeet-ultra-gguf). The weights use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), separate from the application licence.

## Speaker labels

After a recording stops, Nemotron 3 Diarization (through transcribe.cpp) labels
up to eight speakers. A meeting with eight labels shows "8+ speakers", because
one label can then stand for several people. Live labels during recording are
provisional. They and voiceprints use a CAM++ embedding model on ONNX Runtime.

## Architecture

See [`architecture/`](architecture/). The C4 model diagrams and docs there
are authoritative for component boundaries, interfaces, and ownership.
Read [`architecture/README.md`](architecture/README.md) first.

## Connecting an external agent (MCP)

Minutist can run a local Model Context Protocol (MCP) server on loopback so
an external agent can read and (optionally) act on your meetings. It is off by
default: open Settings, find the "Connections (MCP)" section, and turn on
"Enable MCP server (loopback)". The pane then shows the live endpoint URL
(for example `http://127.0.0.1:8765/mcp`) and the bearer token; use "Copy
token" or "Copy command" to take them with you. The token is also stored in the
`mcp_token` file in the app's data directory; delete it and restart to rotate.

To add the server to Claude Code, run the command the pane shows, which is
equivalent to:

```bash
claude mcp add --transport http minutist http://127.0.0.1:8765/mcp \
  --header "Authorization: Bearer <token>"
```

Claude Desktop cannot consume a loopback HTTP server like this one today: its
Settings → Connectors expects a publicly reachable URL, and there is no
desktop extension bridging to a local server at the moment. The write-tool
exposure is a separate opt-in in the same pane; heavy or destructive
operations are never exposed over MCP.

## Workspace layout

```
architecture/     C4 docs + Structurizr DSL + rendered SVGs
crates/
  common/         shared types + trait definitions (the architectural contract)
  audio-capture/  cpal capture + device enumeration
  vad-chunker/    Silero VAD + batched-VAD chunking
  asr-transcribe-cpp/  Cohere Transcribe 2, Parakeet Ultra, VoxLingua107 and legacy Parakeet v3
  diarizer/       speaker diarization: Nemotron 3 offline, CAM++ live labels (on by default)
  summariser/     llama-cpp-2 text-LLM summarisation
  notes-crdt/     Yjs (yrs) notes CRDT + meeting-folder layout (the mobile-cross-compilable leaf)
  persistence/    meeting folders, Opus/AAC audio, transcript/metadata, libsql index, RAG cache
  model-registry/ model download + SHA-256 verification
  settings/       settings schema, store, change notifications
  orchestrator/   recording lifecycle + the live VAD→ASR pipeline
  agent-tools/    the shared chat/MCP tool registry (one Tool trait, one ToolRegistry)
  chat-agent/     llama-cpp-2 chat turn + live co-pilot backend
  mcp-server/     in-process Streamable HTTP MCP server over agent-tools
  doc-convert/    attachment-to-markdown conversion
  rag-retrieval/  chunk fusion (RRF) over the RAG cache
  embedder/       llama-cpp-2 BGE-M3 embedding
  tunnel-client/  connected-tier relay tunnel client (pairing + reconnect)
  sync/           device-to-device notes/media sync (iroh + Yjs)
  sync-ffi/       UniFFI wrapper exposing `sync` to the Android phone companion
  election/       producer-gate host-election state machine
  ipc-bridge/     Tauri command + event surface (tauri-specta bindings)
  headless/       second workspace binary: the user-installed sync hub (`minutist-hub`)
src-tauri/        Tauri 2 app shell (app-main): bootstrap, tray, updater, capabilities
ui/               React 19 + Tiptap + Zustand frontend
spikes/           throwaway Phase-0 API-proof crates, NOT workspace members (build/test manually)
scripts/          build / test / render helpers
.githooks/
  pre-commit      architecture drift guard (install: see below)
```

Component boundaries, the dependency table, and ownership are authoritative in
[`architecture/components.md`](architecture/components.md). The `spikes/` crates
are throwaway Phase-0 API proofs, exempt from the cross-cutting rules; they are
not workspace members, so they neither build nor gate CI.

## Setup

After cloning, configure git for this repo:

```bash
git config core.hooksPath .githooks   # architecture drift guard
git config pull.rebase true           # never merge-pull
git config merge.ff only              # no merge commits; ff-only
```

- **Hook.** The hook fails any commit that touches source under
  `crates/`, `src-tauri/`, or `ui/src/` without also touching
  `architecture/`. See [`architecture/README.md`](architecture/README.md)
  for the rationale.
- **Rebase + ff-only.** Linear history is required. No merge commits.
  See
  [`architecture/agent-dispatch.md`](architecture/agent-dispatch.md) —
  Branch and merge convention.

## Development

Common tasks are wrapped in the [`Makefile`](Makefile) — run `make` (or
`make help`) for the full list:

| Command | Does |
|---|---|
| `make build` | debug build of the whole workspace |
| `make test` | the full default suite — `cargo test --workspace` + the UI build + Vitest |
| `make test-integration` | model-gated integration tests against REAL models + recordings (see below) |
| `make clippy` / `make fmt` | lint / format |
| `make bindings` | regenerate `ui/src/ipc/bindings.ts` from the Rust IPC surface |
| `make render-arch` | re-render the C4 SVGs (needs Docker) |
| `make clean` / `make clean-all` | remove `target/` + `ui/dist` (`clean-all` also drops `ui/node_modules`) |

`bindgen` (pulled in by `llama-cpp-2`) needs `libclang`, so the Makefile sets
`LIBCLANG_PATH=/usr/lib/llvm-18/lib`; override it in the environment if your LLVM
lives elsewhere. Models download on first run; GPU feature flags and the
single-portable-backend artefact policy are documented in
[`architecture/cross-cutting.md`](architecture/cross-cutting.md) under "GPU
portability".

### Integration tests (real models + recordings)

The model-dependent tests (ASR transcription, Gemma summarisation,
speaker diarization) are `#[ignore]`/env-gated so the default suite stays fast and
model-free. To run them directly against real models — the suite that catches
model-integration bugs (e.g. a chat template the bundled llama.cpp can't render)
without a full app rebuild:

```sh
cp tests-local.env.example tests-local.env   # then point the paths at your models
make test-integration                        # or -summary / -asr / -diarize
make test-integration-summary ARGS=summarise_real_recording   # one test
```

`tests-local.env` holds the model paths and a recordings directory
(`MINUTIST_RECORDINGS_DIR`, used by the real-recording summary test); it is
git-excluded (machine-specific). Models already downloaded by the app live under
the app-data dir (`%APPDATA%/ai.minutist/models` — reachable from WSL
via `/mnt/c`).

## CI

GitHub Actions under [`.github/workflows/`](.github/workflows/):

- **`test.yml`** — push / PR. Runs `cargo test --workspace` plus the UI
  build and Vitest suite across ubuntu / windows / macos. CPU-only; no GPU
  feature flags.
- **`build.yml`** — push to `main` + manual dispatch. Builds the one
  release bundle v1 ships per platform (Vulkan on Windows/Linux, Metal on
  macOS) and uploads it as a build artifact. Builds succeed unsigned;
  signing applies only when the signing secrets are present.
- **`release.yml`** — `v*` tags. Same per-OS bundle build with signing +
  notarization (gated on secrets), publishes a GitHub Release and the
  `tauri-plugin-updater` `latest.json` manifest.

[`scripts/generate-update-manifest.py`](scripts/generate-update-manifest.py)
(run via `uv run`) is a fallback for assembling `latest.json` by hand from
built bundles and their `.sig` files, for off-CI release work.

Cross-OS signed builds and the GPU hardware matrix are validated in CI / on
hardware, not locally. The matrix lives in
[`architecture/cross-cutting.md`](architecture/cross-cutting.md) under "GPU
portability".

## Rendering the architecture diagrams

```bash
scripts/render-architecture.sh
```

Requires Docker. Uses `structurizr/structurizr` to export the DSL to
Mermaid, then `minlag/mermaid-cli` to convert to SVG. SVGs are committed
alongside [`architecture/workspace.dsl`](architecture/workspace.dsl).

## Native Windows builds + tests

These run on the Windows side from WSL via `powershell.exe`. The scripts
robocopy-mirror the repo to `C:\Users\anl\minutist`, set up the MSVC dev
shell (vswhere + `Launch-VsDevShell.ps1`), and build/test there. The frontend is
prebuilt in WSL and synced, so Node is not required on Windows.

- **App build** — `make windows-build` (CPU) or `make windows-build-vulkan`
  (GPU), wrapping
  [`scripts/build-windows-app.ps1`](scripts/build-windows-app.ps1). Output is a
  run-from-folder at `dist-windows\minutist[-vulkan]\` (the exe + native DLLs
  + the bundled Silero model) plus a zip; run `minutist.exe` directly, no
  install. It builds with `cargo tauri build --no-bundle` so the webview serves
  the embedded frontend over `tauri://` — a bare `cargo build` is dev-mode and
  points the webview at the (absent) Vite dev server.
- **Gated tests** —
  [`scripts/run-tests-windows.ps1`](scripts/run-tests-windows.ps1) runs the
  env-var-gated MSVC tests (`-Package <crate> -Ignored`).
- **Boot smoke** — [`scripts/smoke-windows.ps1`](scripts/smoke-windows.ps1) and
  [`scripts/verify-windows-zip.ps1`](scripts/verify-windows-zip.ps1) launch the
  built app / unzipped artifact briefly and capture the startup log.

Toolchain: Rust on PATH, Visual Studio Build Tools 2022, LLVM (`libclang.dll`),
and — for the `vulkan` feature — the Vulkan SDK + `ninja`. Edit the env-var paths
at the top of the scripts if your install differs.

## Licence

[AGPL-3.0-only](LICENSE). The licence map is [REUSE.toml](REUSE.toml);
contribution terms (DCO sign-off + inbound grant) are in
[CONTRIBUTING.md](CONTRIBUTING.md). The Minutist name and logo are
trademarks and are not covered by the code licence, see
[TRADEMARKS.md](TRADEMARKS.md). The maintainer also distributes builds and
hosted services under separate commercial terms.
