/**
 * Static attribution data for the About dialog (Phase 7, S6 acceptance:
 * "About dialog lists the bundled-model SPDX licenses + NOTICE/attribution").
 *
 * Sourcing note — the bundled-model rows are NO LONGER mirrored here. The
 * generated `ModelStatus` binding (`ui/src/ipc/bindings.ts`) now carries a
 * `license` field (sourced verbatim from each `resources/models.json` entry),
 * so `About.tsx` derives the model list (id + display_name + license) directly
 * from the models store. `resources/models.json` is the single source of truth
 * for that list; there is no hand-kept per-model mirror on the UI side.
 *
 * The constants below are NOT in the manifest and remain static here:
 * the app version, the major OSS components the app is built on, and the
 * NOTICE line.
 */

export const APP_NAME = "Minutist";

/**
 * Normalise a lowercase SPDX-ish licence identifier (as carried by the model
 * manifest, e.g. `apache-2.0`, `mit`) to its canonical SPDX display form
 * (`Apache-2.0`, `MIT`). Unknown values fall back to the raw string so a new
 * manifest licence still renders something rather than silently dropping.
 */
export function spdxDisplay(license: string): string {
  const known: Record<string, string> = {
    "apache-2.0": "Apache-2.0",
    mit: "MIT",
    openrail: "OpenRAIL",
    "cc-by-4.0": "CC-BY-4.0",
  };
  return known[license.toLowerCase()] ?? license;
}

export type OssComponent = {
  name: string;
  /** SPDX identifier(s) for display. */
  spdx: string;
};

/** Major open-source components the application is built on. */
export const OSS_COMPONENTS: OssComponent[] = [
  { name: "Tauri", spdx: "Apache-2.0 OR MIT" },
  { name: "llama.cpp", spdx: "MIT" },
  { name: "ggml", spdx: "MIT" },
  { name: "transcribe.cpp", spdx: "MIT" },
  { name: "ONNX Runtime", spdx: "MIT" },
  { name: "sherpa-onnx", spdx: "Apache-2.0" },
  { name: "Tiptap", spdx: "MIT" },
  { name: "React", spdx: "MIT" },
];

/** Points the reader to the notices shipped inside the application. */
export const NOTICE_LINE =
  "Licences and notices for the libraries and models are included with the app.";
