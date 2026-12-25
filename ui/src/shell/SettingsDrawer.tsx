/**
 * Settings drawer.
 *
 * A right-anchored slide-in panel that holds the rarely-changed capture /
 * inference configuration that previously lived inline in the top bar: input
 * device, transcription-language hint, diarize-on-stop, GPU acceleration, and
 * system-audio capture. Pulling these out of the masthead keeps the chrome a
 * quiet editorial bar (no overflow) while leaving each setting one click away.
 *
 * Presentational only: it adds no Tauri command. Each control routes through
 * the existing `useRecordingStore` seams (the same ones the inline controls
 * used), so the persistence behaviour — and its tests — are unchanged.
 *
 * Dialog affordances mirror {@link About}: focus moves to the close control on
 * open, Escape and a scrim click dismiss. Rendered in the Editorial Ink
 * language using `theme.css` tokens only.
 */
import { useEffect, useRef, lazy, Suspense, Component } from "react";
import type { ReactNode } from "react";
import { useRecordingStore } from "../state/recording";
import { readDiarizationEnabled } from "../state/diarization-settings";
import { readVoiceprintEnrolmentEnabled } from "../state/voiceprint-settings";
import { readGpuAcceleration } from "../state/gpu-acceleration-settings";
import {
  asrSelectionHelp,
  asrUnavailableMessage,
  forcedCohereNeedsWarning,
  forcedParakeetNeedsWarning,
  isLegacySelection,
  readAsrModelSelection,
} from "../state/asr-model-selection-settings";
import { modelForPurpose } from "../state/model-catalogue";
import { readLiveAgentMode } from "../state/live-agent-settings";
import { readPreloadSummariser } from "../state/preload-summariser-settings";
import { readCaptureSystemAudio } from "../state/system-audio-settings";
import { readAutoStartRecordingOnNewMeeting } from "../state/auto-start-recording-settings";
import { readNotesPaperRules } from "../state/notes-paper-settings";
import { readTheme } from "../state/onboarding-settings";
import { readTranscriptionLanguage } from "../state/transcription-language-settings";
import type {
  AsrModelSelection,
  GpuAcceleration,
  LiveAgentMode,
  Theme,
} from "../ipc/bindings";
import { DevicePicker } from "./DevicePicker";
import { LanguagePicker } from "./LanguagePicker";
import { OutputLanguagePicker } from "./OutputLanguagePicker";
import { VoiceprintPane } from "./VoiceprintPane";
import "./SettingsDrawer.css";

// Error boundary for the lazy MCP pane. A chunk-load failure is silently
// suppressed: the pane is omitted rather than unmounting the whole React tree.
class McpPaneErrorBoundary extends Component<
  { children: ReactNode },
  { failed: boolean }
> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { failed: false };
  }
  static getDerivedStateFromError() {
    return { failed: true };
  }
  override render() {
    if (this.state.failed) return null;
    return this.props.children;
  }
}

// McpSettingsPane is present in every build: the local MCP server is free /
// always-on (issue 0044, D15), so the pane is not gated on VITE_CONNECTED.
// It stays a lazy chunk so the drawer's initial bundle is unchanged.
const LazyMcpSettingsPane = lazy(() =>
  import("./McpSettingsPane").then((m) => ({ default: m.McpSettingsPane })),
);

// SyncSettingsPane (account sign-in + the peer-to-peer notes sync) is present
// only in the connected build, gated by the same VITE_CONNECTED
// literal. The false branch and its `import()` are dead-code-eliminated,
// dropping the pane and its state modules (account-status.ts, sync-status.ts)
// from the free bundle.
//
// Verification: VITE_CONNECTED= npm run build && grep -r "Sync this meeting now" dist/
// → no matches expected in the free bundle.
const LazySyncSettingsPane =
  import.meta.env.VITE_CONNECTED === "1"
    ? lazy(() =>
        import("./SyncSettingsPane").then((m) => ({
          default: m.SyncSettingsPane,
        })),
      )
    : null;

export type SettingsDrawerProps = {
  /** Whether the drawer is shown. */
  open: boolean;
  /** Called when the drawer should close (scrim click, Close button, Esc). */
  onClose: () => void;
  /** Open the About dialog (the affordance lives in this drawer's footer). */
  onAbout: () => void;
};

export function SettingsDrawer({ open, onClose, onAbout }: SettingsDrawerProps) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const settings = useRecordingStore((s) => s.settings);
  const setDiarizationEnabled = useRecordingStore(
    (s) => s.setDiarizationEnabled,
  );
  const setVoiceprintEnrolmentEnabled = useRecordingStore(
    (s) => s.setVoiceprintEnrolmentEnabled,
  );
  const setGpuAcceleration = useRecordingStore((s) => s.setGpuAcceleration);
  const setAsrModelSelection = useRecordingStore(
    (s) => s.setAsrModelSelection,
  );
  const setLiveAgentMode = useRecordingStore((s) => s.setLiveAgentMode);
  const setPreloadSummariser = useRecordingStore(
    (s) => s.setPreloadSummariser,
  );
  const setCaptureSystemAudio = useRecordingStore(
    (s) => s.setCaptureSystemAudio,
  );
  const setAutoStartRecordingOnNewMeeting = useRecordingStore(
    (s) => s.setAutoStartRecordingOnNewMeeting,
  );
  const setTheme = useRecordingStore((s) => s.setTheme);
  const setNotesPaperRules = useRecordingStore((s) => s.setNotesPaperRules);

  const diarizationEnabled = readDiarizationEnabled(settings);
  const voiceprintEnrolmentEnabled = readVoiceprintEnrolmentEnabled(settings);
  const gpuAcceleration = readGpuAcceleration(settings);
  const asrModelSelection = readAsrModelSelection(settings);
  const liveAgentMode = readLiveAgentMode(settings);
  const preloadSummariser = readPreloadSummariser(settings);
  const captureSystemAudio = readCaptureSystemAudio(settings);
  const autoStartRecordingOnNewMeeting =
    readAutoStartRecordingOnNewMeeting(settings);
  const theme = readTheme(settings);
  const notesPaperRules = readNotesPaperRules(settings);
  const transcriptionLanguage = readTranscriptionLanguage(settings);

  // Focus the close control on open, and close on Escape — the minimum dialog
  // affordances; mirrors the About dialog.
  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
      }
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="settings-drawer-overlay" onClick={onClose}>
      <aside
        className="settings-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
        // Keep clicks inside the drawer from bubbling to the dismiss handler.
        onClick={(e) => e.stopPropagation()}
      >
        <header className="settings-drawer__head">
          <h2 className="settings-drawer__title" id="settings-title">
            Settings
          </h2>
          <button
            ref={closeRef}
            type="button"
            className="settings-drawer__close"
            aria-label="Close settings"
            onClick={onClose}
          >
            Done
          </button>
        </header>

        <section className="settings-drawer__group" aria-label="Appearance">
          <h3 className="settings-drawer__group-title">Appearance</h3>
          <div className="settings-drawer__field">
            <label htmlFor="settings-theme">Colour theme</label>
            <select
              id="settings-theme"
              value={theme}
              disabled={settings === null}
              onChange={(e) => void setTheme(e.target.value as Theme)}
            >
              <option value="system">Match system</option>
              <option value="light">Light</option>
              <option value="dark">Dark</option>
            </select>
          </div>
          <label
            className="settings-drawer__toggle"
            title="Show faint horizontal writing-paper rules behind the notes. The oxblood margin rule that separates the timestamp gutter from the text is always shown."
          >
            <input
              type="checkbox"
              checked={notesPaperRules}
              disabled={settings === null}
              onChange={(e) => void setNotesPaperRules(e.target.checked)}
            />
            <span>Ruled writing paper</span>
          </label>
        </section>

        <section className="settings-drawer__group" aria-label="Capture">
          <h3 className="settings-drawer__group-title">Capture</h3>
          <DevicePicker />
          <LanguagePicker />
          <label
            className="settings-drawer__toggle"
            title="Capture the call / system audio and mix it with your microphone so all participants are transcribed. Turn this off if your microphone also picks up the call from your speakers (echo)."
          >
            <input
              type="checkbox"
              checked={captureSystemAudio}
              disabled={settings === null}
              onChange={(e) => void setCaptureSystemAudio(e.target.checked)}
            />
            <span>Capture call / system audio</span>
          </label>
          <label
            className="settings-drawer__toggle"
            title="When off (the default), a new meeting opens a prep screen — set a title, add notes or attachments — and you start recording when ready. When on, recording starts the instant you create a new meeting."
          >
            <input
              type="checkbox"
              checked={autoStartRecordingOnNewMeeting}
              disabled={settings === null}
              onChange={(e) =>
                void setAutoStartRecordingOnNewMeeting(e.target.checked)
              }
            />
            <span>Start recording immediately on a new meeting</span>
          </label>
        </section>

        <section className="settings-drawer__group" aria-label="Processing">
          <h3 className="settings-drawer__group-title">Processing</h3>
          <label
            className="settings-drawer__toggle"
            title="When a recording stops, identify who spoke each line and label them Speaker A / B / C."
          >
            <input
              type="checkbox"
              checked={diarizationEnabled}
              disabled={settings === null}
              onChange={(e) => void setDiarizationEnabled(e.target.checked)}
            />
            <span>Identify speakers</span>
          </label>
          <div className="settings-drawer__field">
            <label className="settings-drawer__toggle">
              <input
                type="checkbox"
                checked={voiceprintEnrolmentEnabled}
                disabled={settings === null}
                aria-describedby="settings-voiceprint-help"
                onChange={(e) =>
                  void setVoiceprintEnrolmentEnabled(e.target.checked)
                }
              />
              <span>Remember named speakers</span>
            </label>
            <p id="settings-voiceprint-help" className="settings-drawer__hint">
              When you name a speaker, the app saves a voiceprint made from their
              voice. In later meetings it fills in the name when the voice is a
              close match, suggests it when it is less sure, and updates the
              voiceprint. A voiceprint is biometric data, so get each
              person&rsquo;s agreement first. Voiceprints stay on this computer.
              Turning this off stops all of this but keeps the voiceprints already
              saved, which you can delete below.
            </p>
          </div>
          {/* TODO: a live "auto-result" indicator (what Auto actually resolved
              on this machine) is deferred — it needs a new IPC payload and is
              out of scope here. The app-startup GPU-probe log
              (`IpcState::log_gpu_probe`) is the diagnostic for now. */}
          <div className="settings-drawer__field">
            <label htmlFor="settings-gpu-acceleration">GPU acceleration</label>
            <select
              id="settings-gpu-acceleration"
              value={gpuAcceleration}
              disabled={settings === null}
              onChange={(e) =>
                void setGpuAcceleration(e.target.value as GpuAcceleration)
              }
            >
              <option value="auto">Auto</option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
            <p className="settings-drawer__hint">
              Auto detects your GPU memory and runs models on GPU when they fit,
              otherwise CPU.
            </p>
          </div>
          <div className="settings-drawer__field">
            <label htmlFor="settings-asr-model">Transcription model</label>
            <select
              id="settings-asr-model"
              value={asrModelSelection}
              disabled={settings === null}
              onChange={(e) =>
                void setAsrModelSelection(e.target.value as AsrModelSelection)
              }
            >
              <option value="auto">Auto</option>
              <option value="parakeet_ultra">
                {modelForPurpose("parakeet_ultra").display_name}
              </option>
              <option value="cohere_nano">
                {modelForPurpose("cohere_nano").display_name}
              </option>
              <option value="cohere_full">
                {modelForPurpose("cohere_full").display_name}
              </option>
              <option value="routed_nano">
                Routed: Nano + Parakeet Ultra
              </option>
              <option value="routed_full">
                Routed: Full + Parakeet Ultra
              </option>
              {isLegacySelection(asrModelSelection) && (
                <option value={asrModelSelection}>
                  {modelForPurpose(asrModelSelection).display_name} (legacy)
                </option>
              )}
            </select>
            <p className="settings-drawer__hint">
              Auto uses {modelForPurpose("cohere_nano").display_name} for
              supported languages and {modelForPurpose("parakeet_ultra").display_name}{" "}
              for Ultra-only languages such as Russian. GPU acceleration
              controls placement, not the Auto model choice.
            </p>
            {asrModelSelection !== "auto" && (
              <p
                className="settings-drawer__hint"
                role={isLegacySelection(asrModelSelection) ? "alert" : undefined}
              >
                {asrSelectionHelp(settings)}
              </p>
            )}
            {forcedParakeetNeedsWarning(
              asrModelSelection,
              transcriptionLanguage,
            ) && (
              <p className="settings-drawer__hint" role="alert">
                This model does not support the selected language. It remains
                selected, but transcription may be unreliable.
              </p>
            )}
            {forcedCohereNeedsWarning(
              asrModelSelection,
              transcriptionLanguage,
            ) && (
              <p className="settings-drawer__hint" role="alert">
                This model does not list the selected language as supported. It
                remains selected, but transcription may be unreliable.
              </p>
            )}
            {(asrModelSelection === "routed_nano" ||
              asrModelSelection === "routed_full") &&
              asrUnavailableMessage(settings) !== "" && (
                <p className="settings-drawer__hint" role="alert">
                  {asrUnavailableMessage(settings)}
                </p>
              )}
          </div>
          <div className="settings-drawer__field">
            <label htmlFor="settings-live-agent">Live assistant</label>
            <select
              id="settings-live-agent"
              value={liveAgentMode}
              disabled={settings === null}
              onChange={(e) =>
                void setLiveAgentMode(e.target.value as LiveAgentMode)
              }
            >
              <option value="off">Off</option>
              <option value="auto">Auto</option>
              <option value="on">On</option>
            </select>
            <p className="settings-drawer__hint">
              Maintains a running digest of the meeting with the chat model during
              recording. Off by default. Auto runs it only on a discrete GPU; On
              forces it on any GPU (on a shared-memory integrated GPU it competes
              with transcription for memory, so leave it Off there).
            </p>
          </div>
          <label
            className="settings-drawer__toggle"
            title="Load the summary & chat model when the app starts (if it is already downloaded) and keep it ready, so the first Summarise or chat is instant. Turn off to load it on first use and keep idle memory lower."
          >
            <input
              type="checkbox"
              checked={preloadSummariser}
              disabled={settings === null}
              onChange={(e) => void setPreloadSummariser(e.target.checked)}
            />
            <span>Keep the summary &amp; chat model loaded</span>
          </label>
          <OutputLanguagePicker />
        </section>

        {LazySyncSettingsPane && (
          <McpPaneErrorBoundary>
            <Suspense fallback={null}>
              <LazySyncSettingsPane />
            </Suspense>
          </McpPaneErrorBoundary>
        )}

        <McpPaneErrorBoundary>
          <Suspense fallback={null}>
            <LazyMcpSettingsPane />
          </Suspense>
        </McpPaneErrorBoundary>

        <VoiceprintPane />

        <footer className="settings-drawer__footer">
          <button
            type="button"
            className="settings-drawer__about"
            aria-haspopup="dialog"
            onClick={onAbout}
          >
            About Minutist
          </button>
        </footer>
      </aside>
    </div>
  );
}
