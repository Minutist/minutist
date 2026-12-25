/**
 * About dialog (Phase 7, S6).
 *
 * Satisfies the acceptance item "About dialog lists the bundled-model SPDX
 * licenses + NOTICE/attribution". The bundled-model rows are derived from the
 * models store (`useModelsStore().models`), whose `ModelStatus` entries carry
 * `display_name` + `license` sourced verbatim from `resources/models.json`.
 * This keeps the list in lockstep with the manifest — no hand-kept mirror to
 * drift. The remaining attribution data (version, OSS components, NOTICE) is
 * static (`about-content.ts`); it is not in the manifest. It adds no Tauri
 * command and issues no raw `invoke`.
 *
 * Rendered in the Editorial Ink language: a centered paper sheet on the warm
 * desk field, reusing the same sheet treatment as the onboarding flow
 * (`--sheet`, `--shadow-sheet`, hairline edge), the single oxblood accent, and
 * `theme.css` tokens only — no hard-coded colour / type / radius.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { getVersion } from "@tauri-apps/api/app";
import { APP_NAME, OSS_COMPONENTS, NOTICE_LINE, spdxDisplay } from "./about-content";
import { shouldUseDevShim } from "../ipc/dev-shim-guard";
import { useModelsStore } from "../state/models";
import { useReportProblemStore } from "../state/report-problem";
import "./About.css";

/** Stable ordering for the bundled-model list: by kind, then id. */
const KIND_ORDER: Record<string, number> = { asr: 0, llm: 1, diarize: 2 };

export type AboutProps = {
  /** Called when the dialog should close (overlay click, Close button, Esc). */
  onClose: () => void;
};

export function About({ onClose }: AboutProps) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const viewLicencesRef = useRef<HTMLButtonElement>(null);
  const [licencesOpen, setLicencesOpen] = useState(false);
  const licencesWereOpen = useRef(false);
  const models = useModelsStore((s) => s.models);
  const report = useReportProblemStore((s) => s.report);
  const reporting = useReportProblemStore((s) => s.reporting);
  const reportStatus = useReportProblemStore((s) => s.status);

  // Real app version at runtime rather than a hand-kept constant — the
  // release build's tauri.conf.json is patched from Cargo.toml/the release
  // tag (see RELEASING.md), so this always matches the built artefact.
  const [version, setVersion] = useState<string | null>(null);
  useEffect(() => {
    if (shouldUseDevShim()) {
      setVersion("0.0.0-dev");
      return;
    }
    void getVersion().then(setVersion);
  }, []);

  // Derive the bundled-model rows from the manifest-backed store. Sorted
  // stably (kind, then id) so the list is deterministic across renders.
  const bundledModels = useMemo(
    () =>
      [...models]
        .sort((a, b) => {
          const ka = KIND_ORDER[a.kind] ?? 99;
          const kb = KIND_ORDER[b.kind] ?? 99;
          return ka - kb || a.id.localeCompare(b.id);
        })
        .map((m) => ({
          id: m.id,
          displayName: m.display_name,
          spdx: spdxDisplay(m.license),
        })),
    [models],
  );

  // Focus Close on open, and the View button on return from the notices view
  // (which focuses its own Back button).
  useEffect(() => {
    if (!licencesOpen) {
      const target = licencesWereOpen.current ? viewLicencesRef : closeRef;
      target.current?.focus();
    }
    licencesWereOpen.current = licencesOpen;
  }, [licencesOpen]);

  // Escape leaves the notices view, or closes the dialog from the About view.
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.stopPropagation();
        if (licencesOpen) setLicencesOpen(false);
        else onClose();
      }
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [licencesOpen, onClose]);

  return (
    <div
      className="about-overlay"
      // Clicking the desk field (outside the sheet) dismisses.
      onClick={onClose}
    >
      <div
        className="about ink-reveal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="about-title"
        // Keep clicks inside the sheet from bubbling to the dismiss handler.
        onClick={(e) => e.stopPropagation()}
      >
        {licencesOpen ? (
          <LicenceNotices onBack={() => setLicencesOpen(false)} />
        ) : (
          <>
            <header className="about__head">
              <h1 className="about__title" id="about-title">
                {APP_NAME}
              </h1>
              <p className="about__version">Version {version ?? "…"}</p>
              <p className="about__lede">
                A calm, local-first place for meeting notes. Transcription,
                speakers, and summary run on this machine using bundled open
                models.
              </p>
            </header>

            <section className="about__section" aria-labelledby="about-models">
              <h2 className="about__section-title" id="about-models">
                Bundled models
              </h2>
              <ul className="about__list">
                {bundledModels.map((model) => (
                  <li key={model.id} className="about__row">
                    <span className="about__row-name">{model.displayName}</span>
                    <span className="about__row-license">{model.spdx}</span>
                  </li>
                ))}
              </ul>
              <p className="about__notice">{NOTICE_LINE}</p>
              <button
                ref={viewLicencesRef}
                type="button"
                className="about__btn"
                onClick={() => setLicencesOpen(true)}
              >
                View licences and notices
              </button>
            </section>

            <section className="about__section" aria-labelledby="about-oss">
              <h2 className="about__section-title" id="about-oss">
                Built with
              </h2>
              <ul className="about__list">
                {OSS_COMPONENTS.map((component) => (
                  <li key={component.name} className="about__row">
                    <span className="about__row-name">{component.name}</span>
                    <span className="about__row-license">{component.spdx}</span>
                  </li>
                ))}
              </ul>
            </section>

            <section className="about__section" aria-labelledby="about-report">
              <h2 className="about__section-title" id="about-report">
                Report a problem
              </h2>
              <p className="about__report-note">
                Opens a pre-filled GitHub issue in your browser. The report
                carries the app version, platform, and a redacted log excerpt,
                never your meeting content. GitHub receives it when the page
                opens, and it is public only if you submit it.
              </p>
              <button
                type="button"
                className="about__btn"
                disabled={reporting}
                onClick={() => void report()}
              >
                Report a problem
              </button>
              {reportStatus && (
                <p className="about__report-status" role="status">
                  {reportStatus}
                </p>
              )}
            </section>

            <footer className="about__footer">
              <button
                ref={closeRef}
                type="button"
                className="about__btn about__btn--primary"
                onClick={onClose}
              >
                Close
              </button>
            </footer>
          </>
        )}
      </div>
    </div>
  );
}

/** The shipped third-party notices, loaded on demand in their own chunk. */
function LicenceNotices({ onBack }: { onBack: () => void }) {
  const backRef = useRef<HTMLButtonElement>(null);
  const [notices, setNotices] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    backRef.current?.focus();
    import("../../../resources/third-party-notices.txt?raw")
      .then((module) => setNotices(module.default))
      .catch(() => setFailed(true));
  }, []);

  return (
    <>
      <header className="about__head">
        <h1 className="about__title" id="about-title">
          Licences and notices
        </h1>
      </header>
      {failed && (
        <p className="about__report-status" role="alert">
          Could not load the licences and notices.
        </p>
      )}
      {notices !== null && (
        <pre
          className="about__licences"
          role="region"
          aria-label="Licences and notices text"
          tabIndex={0}
        >
          {notices}
        </pre>
      )}
      <footer className="about__footer">
        <button
          ref={backRef}
          type="button"
          className="about__btn about__btn--primary"
          onClick={onBack}
        >
          Back
        </button>
      </footer>
    </>
  );
}
