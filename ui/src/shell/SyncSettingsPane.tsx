/**
 * Sync settings pane (WS4-B S5), including account sign-in (WS4-A S5b).
 *
 * Signing in to a Minutist account is the ONLY way cross-device sync turns
 * on — a "Log in" button drives a device-code pairing and a status line
 * reflects whether this device is signed in. There is no separate enable
 * toggle, no pairing code shown when the browser URL that opens already
 * carries it (`code_required`), and no manual device-to-device ticket
 * pairing — every device on the account syncs with this one automatically
 * once signed in.
 *
 * Also shows the live sync engine status (from `sync_status`) and a 'Sync
 * now' action (scoped to the open meeting when available), and — while
 * signed in — a device-confirmation section (0054 gap 3): the account
 * directory can offer a peer, but it only becomes authorised to hold the
 * account content key once the user confirms its six-digit safety code
 * matches the one shown on that device. Confirming only records the
 * decision; the account-refresh loop delivers the key on its own next sweep,
 * so the button never dials or blocks.
 *
 * Honest about the channel (D4): sync is end-to-end between the user's own
 * devices. It is unrelated to the local MCP server (a separate,
 * non-account-gated feature under Connections below), which is the channel
 * that transits meeting content to an external agent's vendor by design (D5).
 *
 * Rendered in the Editorial Ink language using `theme.css` tokens only.
 * Present only in the connected build (VITE_CONNECTED-gated in SettingsDrawer).
 */
import { useEffect, useState } from "react";
import { useAccountStatusStore } from "../state/account-status";
import { useSyncStatusStore } from "../state/sync-status";
import { useEnrolmentStatusStore } from "../state/enrolment-status";
import { useMeetingsStore } from "../state/meetings";
import type { AccountStatus, SyncStatus } from "../ipc/bindings";

/** How often the pane re-polls `sync_enrolment_status` while mounted. Both
 * `pending_enrolments` and `is_enrolled_self` are cheap local engine reads
 * (no network I/O), and there is no backend event for "a new peer appeared",
 * so a plain interval is the lowest-effort correct option. */
const ENROLMENT_POLL_INTERVAL_MS = 20_000;

/** Plain-English label for each account sign-in state. */
function accountStatusLabel(status: AccountStatus): string {
  switch (status) {
    case "signed_out":
      return "Not signed in";
    case "pairing":
      return "Signing in — approve in your browser";
    case "signed_in":
      return "Signed in";
  }
}

/** Plain-English label for each sync engine state. */
function statusLabel(status: SyncStatus): string {
  switch (status.kind) {
    case "disabled":
      return "Disabled";
    case "idle":
      return "Ready";
    case "connecting":
      return "Connecting…";
    case "syncing":
      return "Syncing…";
    case "error":
      return `Error: ${status.message}`;
  }
}

export function SyncSettingsPane() {
  const accountSnapshot = useAccountStatusStore((s) => s.snapshot);
  const userCode = useAccountStatusStore((s) => s.userCode);
  const codeRequired = useAccountStatusStore((s) => s.codeRequired);
  const accountError = useAccountStatusStore((s) => s.lastError);
  const refreshAccount = useAccountStatusStore((s) => s.refresh);
  const beginPairing = useAccountStatusStore((s) => s.beginPairing);
  const signOut = useAccountStatusStore((s) => s.signOut);

  const status = useSyncStatusStore((s) => s.status);
  const inProgress = useSyncStatusStore((s) => s.inProgress);
  const lastError = useSyncStatusStore((s) => s.lastError);
  const refresh = useSyncStatusStore((s) => s.refresh);
  const syncNow = useSyncStatusStore((s) => s.syncNow);

  const pendingEnrolments = useEnrolmentStatusStore((s) => s.pending);
  const selfEnrolled = useEnrolmentStatusStore((s) => s.selfEnrolled);
  const decidingPeerId = useEnrolmentStatusStore((s) => s.decidingPeerId);
  const enrolmentError = useEnrolmentStatusStore((s) => s.lastError);
  const refreshEnrolment = useEnrolmentStatusStore((s) => s.refresh);
  const confirmEnrolment = useEnrolmentStatusStore((s) => s.confirm);
  const refuseEnrolment = useEnrolmentStatusStore((s) => s.refuse);

  // The currently open meeting, for the per-meeting 'Sync now' action.
  const openMeetingId = useMeetingsStore((s) => s.openMeetingId);

  const [syncNowPending, setSyncNowPending] = useState(false);

  // Fetch status on mount so the pane opens with the live state, then poll
  // the enrolment snapshot on an interval for as long as the pane stays
  // mounted (there is no backend event for "a new peer appeared").
  useEffect(() => {
    void refreshAccount();
    void refresh();
    void refreshEnrolment();
    const id = window.setInterval(
      () => void refreshEnrolment(),
      ENROLMENT_POLL_INTERVAL_MS,
    );
    return () => window.clearInterval(id);
  }, [refreshAccount, refresh, refreshEnrolment]);

  const handleSyncNow = async () => {
    if (!openMeetingId) return;
    setSyncNowPending(true);
    try {
      await syncNow(openMeetingId);
    } finally {
      setSyncNowPending(false);
    }
  };

  const accountState = accountSnapshot?.status ?? "signed_out";
  const account = accountSnapshot?.account_id ?? null;
  const signedIn = account !== null;

  return (
    <section className="settings-drawer__group" aria-label="Sync">
      <h3 className="settings-drawer__group-title">Sync</h3>

      <div className="settings-drawer__field" aria-label="Account">
        <label>Account</label>
        <div className="settings-drawer__mcp-endpoint">
          <code>{accountStatusLabel(accountState)}</code>
        </div>
        {signedIn && (
          <p className="settings-drawer__hint">
            Signed in as <code>{account}</code> — sync engine:{" "}
            <code>{status !== null ? statusLabel(status) : "—"}</code>. Every
            device signed in to this account syncs with this one
            automatically.
          </p>
        )}
        {inProgress && (
          <p className="settings-drawer__hint" aria-label="Sync progress">
            {inProgress.label}
            {inProgress.fraction !== null
              ? ` ${Math.round(inProgress.fraction * 100)}%`
              : ""}
          </p>
        )}

        {accountState === "pairing" && userCode && codeRequired && (
          <div className="settings-drawer__field" aria-label="Pairing code">
            <label>Pairing code</label>
            <div className="settings-drawer__mcp-endpoint">
              <code className="settings-drawer__mcp-token">{userCode}</code>
            </div>
            <p className="settings-drawer__hint">
              A browser window should have opened. Sign in to your Minutist
              account and enter the code above to finish.
            </p>
          </div>
        )}
        {accountState === "pairing" && userCode && !codeRequired && (
          <p className="settings-drawer__hint">
            A browser window should have opened with the pairing already
            filled in. Sign in to your Minutist account to finish.
          </p>
        )}

        <div className="settings-drawer__field">
          {signedIn ? (
            <button
              type="button"
              className="settings-drawer__about"
              onClick={() => void signOut()}
            >
              Sign out
            </button>
          ) : (
            <button
              type="button"
              className="settings-drawer__about"
              disabled={accountState === "pairing"}
              onClick={() => void beginPairing()}
            >
              {accountState === "pairing" ? "Signing in…" : "Log in"}
            </button>
          )}
        </div>

        {accountError && (
          <p className="settings-drawer__hint settings-drawer__hint--warn">
            {accountError}
          </p>
        )}
      </div>

      {signedIn && (
        <div
          className="settings-drawer__field"
          aria-label="Device confirmation"
        >
          <label>Devices needing confirmation</label>

          {pendingEnrolments.length === 0 && selfEnrolled === false && (
            <p className="settings-drawer__hint">
              Waiting for one of your other devices to confirm this one.
            </p>
          )}
          {pendingEnrolments.length === 0 && selfEnrolled !== false && (
            <p className="settings-drawer__hint">
              No devices waiting on a decision.
            </p>
          )}

          {pendingEnrolments.length > 0 && (
            <p className="settings-drawer__hint">
              Open each of your other devices' own confirmation screen (e.g.{" "}
              <code>minutist-hub confirm</code> on a hub) — it shows a code
              for this device. Confirm whichever pair below matches, on
              both devices.
            </p>
          )}

          {pendingEnrolments.map((p) => (
            <div
              key={p.peer_id}
              className="settings-drawer__field"
              aria-label="Pending device"
            >
              <div className="settings-drawer__mcp-endpoint">
                <code className="settings-drawer__mcp-token">
                  {p.safety_code}
                </code>
              </div>
              <button
                type="button"
                className="settings-drawer__about"
                disabled={decidingPeerId === p.peer_id}
                onClick={() => void confirmEnrolment(p.peer_id)}
              >
                {decidingPeerId === p.peer_id
                  ? "Confirming…"
                  : "Confirm — it matches"}
              </button>
              <button
                type="button"
                className="settings-drawer__about settings-drawer__about--danger"
                disabled={decidingPeerId === p.peer_id}
                onClick={() => void refuseEnrolment(p.peer_id)}
              >
                Not this device
              </button>
            </div>
          ))}

          {enrolmentError && (
            <p className="settings-drawer__hint settings-drawer__hint--warn">
              {enrolmentError}
            </p>
          )}
        </div>
      )}

      {openMeetingId && (
        <div className="settings-drawer__field">
          <button
            type="button"
            className="settings-drawer__about"
            disabled={syncNowPending || status?.kind === "disabled"}
            onClick={() => void handleSyncNow()}
          >
            {syncNowPending ? "Syncing…" : "Sync this meeting now"}
          </button>
          <p className="settings-drawer__hint">
            Syncs the open meeting&rsquo;s notes, recording, transcript and
            summary with your linked devices.
            Progress appears in the meeting list row while the transfer runs.
          </p>
        </div>
      )}

      {lastError && (
        <p className="settings-drawer__hint settings-drawer__hint--warn">
          {lastError}
        </p>
      )}
    </section>
  );
}
