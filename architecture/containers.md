# C4 Level 2 — Containers

![Containers](L2_Containers.svg)

## Containers

| Container | Tech | Lifetime | Responsibility |
|---|---|---|---|
| **Webview UI** | React 19 + TypeScript + Tiptap, inside a Tauri webview | Per-window | Notes editor, transcript pane, meeting controls, audio meter, meeting-list view. No business logic. |
| **Rust core** | Tauri 2 main process | Per app instance | All native subsystems — audio, ASR, diarization, summarisation, persistence, settings. Exposes a typed command + event surface to the webview, and (Phase 10, settings-gated/off-by-default) an in-process **Streamable HTTP MCP server** on loopback (`127.0.0.1:{mcp_port}/mcp`, bearer + Host/Origin) projecting the `agent-tools` registry to external agents. |
| **llama.cpp** | Bundled native lib, Vulkan / Metal / CPU | Loaded per model | Summary-LLM inference and vision OCR. |
| **transcribe.cpp** | Bundled native lib, Vulkan / Metal / CPU | Loaded per ASR model | Parakeet TDT v3/Ultra and Cohere Transcribe 2 (default) inference; VoxLingua107 language ID. |
| **libsql index** | SQLite file at `{app-data}/index.db` | Per app instance, persistent | Fast list / search over per-meeting metadata. |
| **Meeting filesystem** | Per-meeting directories under `{app-data}/meetings/{uuid}/` | Persistent | Authoritative store for audio, transcript, notes, summary, metadata. |
| **Minutist Server** | Rust headless binary (`minutist-hub`), tokio multi-threaded; systemd unit / OCI container | Always-on, user-installed (optional) | The user's own always-on node: a sync hub other devices converge through, and (post-launch) a GPU processing node. Pairs into the device mesh like a desktop; holds meeting plaintext in its OWN data root. The user owns the hardware, so it sits in the same trust boundary as the desktop — distinct from the hosted relay, which only ever brokers ciphertext. |

## Native inference runtimes

The model catalogue declares the runtime format and files each consumer opens:

- transcribe.cpp loads the single-file GGUFs for Parakeet TDT v3 and Ultra, Cohere Transcribe 2 (Nano and full, the default engine), and the VoxLingua107 language-ID model.
- llama.cpp loads summary/chat weights, retrieval embeddings and document
  vision projectors. These GGUFs are not interchangeable with transcribe.cpp
  ASR conversions.
- sherpa-onnx loads the ONNX segmentation and speaker-embedding models used
  for offline diarization. ONNX Runtime, linked through `ort`, loads the same
  speaker-embedding model for live labels and voiceprints, and the Silero VAD.

Runtime selection follows the declared catalogue format, not a `.gguf` or
`.onnx` directory scan. Windows packages isolate transcribe.cpp's GGML in
shared DLLs from the statically linked llama.cpp runtime.

## Data flow

```
mic ─▶ Rust core ─▶ webview              (audio meter; transcript events)
       Rust core ─▶ filesystem            (audio.opus, transcript.json,
                                            notes.json, summary.md)
       Rust core ─▶ libsql                (metadata index)
       Rust core ◀─ webview               (commands: start/stop, save notes,
                                            run summary, open meeting)
       Rust core ◀▶ transcribe.cpp       (Parakeet v3/Ultra and Cohere ASR, VoxLingua107 language ID, FFI)
       Rust core ◀▶ llama.cpp             (summary + chat inference, embeddings, vision OCR, FFI)
       Rust core ◀▶ sherpa-onnx           (diarization inference, FFI)
       Rust core ◀▶ Minutist Server       (notes + media sync over iroh QUIC;
                                            converges through the user's own box)
       Rust core ─▶ iroh relay            (NAT traversal / relay fallback;
       Minutist Server ─▶ iroh relay       ciphertext only — never plaintext)

External MCP client ─▶ Rust core      (Streamable HTTP, loopback,
                                       bearer; tools/list+call)
```

The webview never reaches a native lib or the filesystem directly. All
its writes go through the Rust core's IPC surface, and all its reads
come back as typed events. An **external MCP client** reaches the Rust core's
MCP server directly over loopback Streamable HTTP — never the filesystem or a
native lib directly; it sees only the `agent-tools` registry the internal agent
uses (read tools, the gated reversible writes, and `send_to_internal_agent`).

The **Minutist Server** (when the user deploys one) is another peer in the device
mesh: the desktop and the server reconcile notes (Yjs CRDT) and meeting media
(content-addressed blobs) directly over iroh QUIC, so two sometimes-online
devices converge through the user's own always-on box. The hosted iroh relay only
brokers connectivity (NAT traversal / fallback) and sees ciphertext — for users
who deploy the server there is no Minutist-resident copy of the data, even
encrypted, unlike the deferred encrypted relay inbox. The server holds plaintext,
but on hardware the user owns and controls, so it sits within the same trust
boundary as the desktop; the relay never holds plaintext.

## Process model

Single process. Tauri runs the Rust core; the webview runs in an
embedded webview engine (WebView2 / WebKit / WebKitGTK) hosted by the
same process. No worker subprocesses in v1.

The Phase-10 MCP HTTP listener is **not** a subprocess: it is a tokio task in the
same Rust-core process (spawned from `setup()` via `tauri::async_runtime::spawn`),
which is exactly the "move work to a dedicated tokio task pool" mitigation below
— and it must be in-process to honour the single-writer rule, which applies **per
data root**: `persistence` is the sole opener of the `index.db` + meeting folders
under a given `{app-data}` root, so two processes sharing one root would violate
it. The desktop has no external helper processes sharing ITS root. The headless
server (the **Minutist Server** in the Containers table) is a separate process —
normally on a separate machine — but it runs over its OWN, non-overlapping data
root, so it never contends with the desktop for the same files.

If profiling shows the ASR or summarisation workload starves the UI
thread, the first mitigation is to move that work to a dedicated tokio
task pool (already the plan — see `cross-cutting.md`). Spinning up a
subprocess only becomes a question if pinning whole CPU cores to ASR is
needed; that decision is deferred until evidence demands it.

## Bundle topology

**Partially wired.** `src-tauri/tauri.conf.json` now declares a
`bundle.resources` entry shipping the Silero VAD ONNX model (see below); the
native-lib sub-trees (`llama/`, `sherpa/`) and the `ui/` staging remain
intended-but-not-yet-wired. Productionising the rest of the bundle
(per-platform native-lib staging) is open work.

```
minutist(.exe)                          Tauri binary (Rust core + webview host)
├── resources/
│   └── _up_/resources/silero/             Silero VAD ONNX (wired via bundle.resources)
│       └── silero_vad_v4.onnx             (~1.8 MB; the `_up_` segment is Tauri's
│                                           parent-dir-traversal mangling of the
│                                           "../resources/silero/..." config entry)
├── resources/                             (intended; not yet wired)
│   ├── llama/                             llama.cpp shared libs (per platform)
│   ├── sherpa/                            sherpa-onnx shared libs
│   └── ui/                                Built React bundle
└── (no LLM/ASR/diarizer models bundled — downloaded on first run)
```

The Silero VAD model is the one bundled model file (see
`cross-cutting.md` "Model lifecycle — Exception: Silero VAD"): app-main resolves
it at startup via `BaseDirectory::Resource` and plumbs the path to `vad-chunker`
through `MINUTIST_SILERO_PATH`. The large ASR / LLM / diarizer weights are
**not** in the bundle. The installer is targeted at ~50-100 MB; the first-run
flow downloads ~2-4 GB of model weights to the app data directory.
