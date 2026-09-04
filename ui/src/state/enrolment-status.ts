/**
 * Device-confirmation live-state store (issue 0054 gap 3).
 *
 * Holds the enrolment snapshot sourced from `sync_enrolment_status`: whether
 * this device itself holds the account content key (`selfEnrolled`), and
 * which account-directory-offered peers still need a decision (`pending`,
 * each with the six-digit code to compare against that device's screen).
 *
 * `selfEnrolled === false` alone is NOT a prompt — it also covers "waiting
 * for another device to confirm this one" and "directory not polled yet",
 * which are indistinguishable without more information. Only a non-empty
 * `pending` list is ever a decision the user must make. `SyncSettingsPane`
 * polls `refresh()` on an interval while mounted (there is no backend event
 * for "a new peer appeared"; both `pending_enrolments` and
 * `is_enrolled_self` are cheap local reads on the engine, so polling is
 * low-cost).
 *
 * `confirm`/`refuse` call `sync_confirm_enrolment`/`sync_refuse_enrolment`,
 * which only record the decision (no dial) — the account-refresh loop
 * delivers the content key to a confirmed peer on its own next sweep.
 */
import { create } from "zustand";
import { commands, unwrap } from "../ipc/client";
import type { PendingEnrolment } from "../ipc/bindings";

export type EnrolmentStatusStore = {
  /** Peers awaiting a decision, or `[]` before the first fetch. */
  pending: PendingEnrolment[];
  /**
   * Whether this device holds the account content key, or `null` before the
   * first fetch. `false` is not itself a prompt — see the module doc.
   */
  selfEnrolled: boolean | null;
  /** The peer id currently being confirmed/refused, or `null`. */
  decidingPeerId: string | null;
  /** A human-readable error from the last fetch/decision, or `null`. */
  lastError: string | null;
  /** Re-fetch `sync_enrolment_status`. */
  refresh: () => Promise<void>;
  /** Confirm a pending peer is a device the user owns. */
  confirm: (peerId: string) => Promise<void>;
  /** Refuse a pending peer. */
  refuse: (peerId: string) => Promise<void>;
};

export const useEnrolmentStatusStore = create<EnrolmentStatusStore>(
  (set) => ({
    pending: [],
    selfEnrolled: null,
    decidingPeerId: null,
    lastError: null,

    refresh: async () => {
      try {
        const snapshot = unwrap(await commands.syncEnrolmentStatus());
        set({ pending: snapshot.pending, selfEnrolled: snapshot.self_enrolled });
      } catch (err) {
        set({ lastError: err instanceof Error ? err.message : String(err) });
      }
    },

    confirm: async (peerId) => {
      set({ decidingPeerId: peerId, lastError: null });
      try {
        unwrap(await commands.syncConfirmEnrolment(peerId));
        set((s) => ({
          pending: s.pending.filter((p) => p.peer_id !== peerId),
        }));
      } catch (err) {
        set({ lastError: err instanceof Error ? err.message : String(err) });
      } finally {
        set({ decidingPeerId: null });
      }
    },

    refuse: async (peerId) => {
      set({ decidingPeerId: peerId, lastError: null });
      try {
        unwrap(await commands.syncRefuseEnrolment(peerId));
        set((s) => ({
          pending: s.pending.filter((p) => p.peer_id !== peerId),
        }));
      } catch (err) {
        set({ lastError: err instanceof Error ? err.message : String(err) });
      } finally {
        set({ decidingPeerId: null });
      }
    },
  }),
);
