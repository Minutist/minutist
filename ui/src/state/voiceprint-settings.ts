/**
 * Voiceprint settings helpers.
 *
 * `settings.voiceprint_enrolment_enabled` gates saving and matching speaker
 * voiceprints. It is owned by the `settings` crate and defaults to `false`,
 * because a voiceprint is biometric data.
 */
import type { Settings } from "../ipc/bindings";

/**
 * Read the voiceprint-enrolment flag from a settings snapshot.
 *
 * Defaults to `false` (off) when the field is absent or the snapshot is `null`
 * (not yet loaded).
 */
export function readVoiceprintEnrolmentEnabled(
  settings: Settings | null,
): boolean {
  return settings?.voiceprint_enrolment_enabled === true;
}

/**
 * Return a copy of `settings` with the voiceprint-enrolment flag set, preserving
 * every other field.
 */
export function withVoiceprintEnrolmentEnabled(
  settings: Settings,
  enabled: boolean,
): Settings {
  return { ...settings, voiceprint_enrolment_enabled: enabled };
}
