//! Round-trip proof for the WS4-B derived-artifact sync protocol
//! ([`sync::artifacts_proto`]).
//!
//! Two `SyncEngine`s, each backed by its own temp meetings root sharing the SAME
//! `meeting_id`, reconcile a meeting's DERIVED outputs — `transcript.json` and
//! `summary.md` — over a real (relay-less, loopback) iroh connection. The bytes
//! travel over the blobs ALPN, named by an authority-stamped manifest exchanged
//! over the sync ALPN.
//!
//! Unlike the media counterpart (`media_sync.rs`, content-addressed immutable
//! blobs), a derived artifact is MUTABLE: the headline case here proves a NEWER
//! producer copy supersedes a stale consumer copy and is NOT clobbered by it
//! (`planning/DESIGN_artifacts.md` §2).

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::Arc;

use iroh::EndpointAddr;
use minutist_common::{AsrProvenance, HostRef, MeetingId, ProcessingLifecycle, Segment};
use notes_crdt::MeetingFolder;
use sync::identity::DeviceIdentity;
use sync::ContentKey;
use sync::SyncEngine;

/// Loopback `EndpointAddr` for `engine` (its id + each bound port against
/// `127.0.0.1`) — mirrors the media/notes round-trip helper.
fn direct_addr(engine: &SyncEngine) -> EndpointAddr {
    let mut addr = EndpointAddr::new(engine.endpoint_id());
    for sock in engine.bound_sockets() {
        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), sock.port());
        addr = addr.with_ip_addr(loopback);
    }
    addr
}

/// Start two relay-less engines bound to `root_a` / `root_b` and cross-inject their
/// loopback addresses (the out-of-band MUTUAL pairing the account service does).
async fn paired_engines(root_a: &Path, root_b: &Path) -> (SyncEngine, SyncEngine) {
    let id_a = DeviceIdentity::load_or_generate(root_a).expect("identity a");
    let id_b = DeviceIdentity::load_or_generate(root_b).expect("identity b");
    let a = SyncEngine::start_direct(
        id_a,
        Some(ContentKey::for_tests()),
        root_a.to_path_buf(),
        Arc::new(sync::blobs::NoPurge),
    )
    .await
    .expect("engine a");
    let b = SyncEngine::start_direct(
        id_b,
        Some(ContentKey::for_tests()),
        root_b.to_path_buf(),
        Arc::new(sync::blobs::NoPurge),
    )
    .await
    .expect("engine b");
    a.add_peer(direct_addr(&b));
    b.add_peer(direct_addr(&a));
    (a, b)
}

/// Seed a meeting that this device PRODUCED: write `transcript.json` + `summary.md`
/// and set the local `Processed { processed_by, at }` so the artifact import stamps
/// the producer authority on its manifest.
async fn seed_processed(
    root: &Path,
    id: MeetingId,
    transcript: &[u8],
    summary: &[u8],
    host: &str,
    at: &str,
) {
    // `ensure` seeds a placeholder `metadata.json` (the RMW in
    // `apply_processing_lifecycle` needs one); `create` would only make the dir.
    MeetingFolder::ensure(root, id).expect("ensure meeting folder");
    let dir = root.join(id.0.to_string());
    std::fs::write(dir.join("transcript.json"), transcript).expect("write transcript.json");
    std::fs::write(dir.join("summary.md"), summary).expect("write summary.md");
    persistence::meeting_ops::apply_processing_lifecycle(
        root,
        id,
        ProcessingLifecycle::Processed {
            processed_by: HostRef(host.to_string()),
            at: at.to_string(),
        },
    )
    .await
    .expect("set Processed");
}

/// Read a meeting artifact's on-disk bytes.
fn read_artifact(root: &Path, id: MeetingId, rel: &str) -> Vec<u8> {
    std::fs::read(root.join(id.0.to_string()).join(rel))
        .unwrap_or_else(|e| panic!("read {rel} under {root:?}: {e}"))
}

#[tokio::test]
async fn artifacts_round_trip_transcript_and_summary() {
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    // A produced the meeting; B has only the (empty) meeting folder.
    let meeting = MeetingId::new();
    // One span carries per-span ASR provenance: the model, the user's language
    // choice, and a routing estimate. `detected_language` stays genuinely absent
    // (routing evidence is never a recogniser output), and it must survive the
    // sync as written.
    let segments = vec![Segment {
        start_ms: 0,
        end_ms: 1200,
        text: "hello".to_string(),
        speaker_id: Some("A".to_string()),
        confidence: None,
        words: Vec::new(),
        shared_speakers: Vec::new(),
        asr: Some(AsrProvenance {
            model_id: "parakeet-tdt-0.6b-v3".to_string(),
            user_language: Some("en".to_string()),
            routing_language: Some("fr".to_string()),
            requested_language: None,
            detected_language: None,
        }),
    }];
    let transcript = serde_json::to_vec(&segments).expect("serialise transcript");
    let summary = b"# Summary\n\nThe meeting happened.".repeat(4);
    seed_processed(
        root_a,
        meeting,
        &transcript,
        &summary,
        "host-a",
        "2026-06-30T10:00:00Z",
    )
    .await;
    MeetingFolder::ensure(root_b, meeting).expect("ensure folder b");

    let (a, b) = paired_engines(root_a, root_b).await;

    // A initiates an artifact reconciliation with B.
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("reconcile artifacts a -> b");

    // B received both derived files, byte-identical.
    assert_eq!(
        read_artifact(root_b, meeting, "transcript.json"),
        transcript,
        "B's transcript must be byte-identical to A's"
    );
    assert_eq!(
        read_artifact(root_b, meeting, "summary.md"),
        summary,
        "B's summary must be byte-identical to A's"
    );

    // The received raw artifact still carries the span's ASR provenance intact.
    let received: Vec<Segment> =
        serde_json::from_slice(&read_artifact(root_b, meeting, "transcript.json"))
            .expect("B's transcript.json parses as segments");
    assert_eq!(
        received[0].asr, segments[0].asr,
        "B's received span must retain its ASR provenance (no estimate promoted to detected)"
    );

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn reprocess_newer_copy_supersedes_and_stale_does_not_clobber() {
    // The headline anti-clobber: A produces v1, syncs to B; A reprocesses to a
    // NEWER v2; on the next sync B takes v2 (it strictly supersedes its v1) and A's
    // v2 is NOT overwritten by B's stale v1. This is exactly the relay-clobber the
    // per-entry, byte-bound authority model exists to prevent (DESIGN §2).
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    let meeting = MeetingId::new();
    let v1 = br#"[{"v":1}]"#.to_vec();
    let summary = b"# Summary v1".to_vec();
    seed_processed(
        root_a,
        meeting,
        &v1,
        &summary,
        "host-a",
        "2026-06-30T10:00:00Z",
    )
    .await;
    MeetingFolder::ensure(root_b, meeting).expect("ensure folder b");

    let (a, b) = paired_engines(root_a, root_b).await;

    // First sync: B gets v1 and records its authority (v1, host-a, T1).
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("sync v1 a -> b");
    assert_eq!(read_artifact(root_b, meeting, "transcript.json"), v1);

    // A reprocesses: a NEWER transcript v2 at T2 > T1 (summary unchanged).
    let v2 = br#"[{"v":2},{"v":2}]"#.to_vec();
    std::fs::write(
        root_a.join(meeting.0.to_string()).join("transcript.json"),
        &v2,
    )
    .expect("rewrite transcript v2");
    persistence::meeting_ops::apply_processing_lifecycle(
        root_a,
        meeting,
        ProcessingLifecycle::Processed {
            processed_by: HostRef("host-a".to_string()),
            at: "2026-06-30T11:00:00Z".to_string(),
        },
    )
    .await
    .expect("reprocess to T2");

    // Second sync: B pulls v2 (supersedes its v1); A keeps v2 (B's v1 is older, so
    // it never supersedes A's copy).
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("sync v2 a -> b");
    assert_eq!(
        read_artifact(root_b, meeting, "transcript.json"),
        v2,
        "B must take the newer producer copy"
    );
    assert_eq!(
        read_artifact(root_a, meeting, "transcript.json"),
        v2,
        "A's newer copy must not be clobbered by B's stale one"
    );

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn peer_copy_does_not_overwrite_unprovable_local_bytes() {
    // Silent-loss guard: B holds NEWER transcript bytes it cannot stamp (present on
    // disk, but the meeting is not locally Processed and there is no authority
    // record — e.g. produced before a Processed flip, or a lost authority store), so
    // B advertises nothing for it. A offers an OLDER, validly-stamped copy. The pull
    // must NOT treat "B advertises none" as "B lacks it" and overwrite B's newer
    // bytes — B keeps its local file.
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    let meeting = MeetingId::new();
    // A: an older, stamped transcript.
    let a_bytes = br#"[{"v":"a-older"}]"#.to_vec();
    seed_processed(
        root_a,
        meeting,
        &a_bytes,
        b"# A",
        "host-a",
        "2026-06-30T10:00:00Z",
    )
    .await;
    // B: a newer transcript on disk, but NOT Processed and with no authority record
    // (ensure seeds metadata as Local). B will not advertise it.
    let b_bytes = br#"[{"v":"b-newer-unprovable"}]"#.to_vec();
    MeetingFolder::ensure(root_b, meeting).expect("ensure folder b");
    std::fs::write(
        root_b.join(meeting.0.to_string()).join("transcript.json"),
        &b_bytes,
    )
    .expect("write b transcript");

    let (a, b) = paired_engines(root_a, root_b).await;

    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("reconcile a -> b");

    // B's unprovable local bytes are intact — NOT clobbered by A's older copy.
    assert_eq!(
        read_artifact(root_b, meeting, "transcript.json"),
        b_bytes,
        "B's newer unstampable local bytes must not be overwritten by an older peer copy"
    );
    // A keeps its own copy (B advertised nothing for A to pull).
    assert_eq!(read_artifact(root_a, meeting, "transcript.json"), a_bytes);

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn sync_is_noop_when_both_already_hold_the_artifacts() {
    // Both devices already hold byte-identical artifacts for the same meeting. A
    // full reconciliation converges cleanly (a no-op): every entry is byte-identical
    // so nothing is pulled, and both files stay unchanged.
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    let meeting = MeetingId::new();
    let transcript = br#"[{"speaker_id":"A","text":"converged"}]"#.repeat(4);
    let summary = b"# Converged summary".to_vec();
    seed_processed(
        root_a,
        meeting,
        &transcript,
        &summary,
        "host-a",
        "2026-06-30T10:00:00Z",
    )
    .await;
    seed_processed(
        root_b,
        meeting,
        &transcript,
        &summary,
        "host-a",
        "2026-06-30T10:00:00Z",
    )
    .await;

    let (a, b) = paired_engines(root_a, root_b).await;

    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("no-op artifact reconcile a -> b");

    // Both files unchanged and still byte-identical on both sides.
    assert_eq!(
        read_artifact(root_a, meeting, "transcript.json"),
        transcript
    );
    assert_eq!(
        read_artifact(root_b, meeting, "transcript.json"),
        transcript
    );
    assert_eq!(read_artifact(root_a, meeting, "summary.md"), summary);
    assert_eq!(read_artifact(root_b, meeting, "summary.md"), summary);

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}

/// A meeting id with nothing behind it on either side must not materialise a
/// folder just because it was named in an artifacts-sync stream header —
/// `respond_artifacts_sync` no longer calls `MeetingFolder::ensure`;
/// `import_artifacts` is a no-op (`path.is_file()` is false for every
/// artifact rel) and the fs blob store's own export is what creates a
/// directory, only once there is an actual artifact to write.
#[tokio::test]
async fn artifacts_sync_creates_no_placeholder_for_a_content_less_meeting() {
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    let meeting = MeetingId::new();

    let (a, b) = paired_engines(root_a, root_b).await;
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("reconcile artifacts a -> b");

    assert!(
        !root_a.join(meeting.0.to_string()).exists(),
        "A must not gain a placeholder folder for a meeting neither side holds"
    );
    assert!(
        !root_b.join(meeting.0.to_string()).exists(),
        "B must not gain a placeholder folder for a meeting neither side holds"
    );

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn transcript_hook_fires_only_when_received_transcript_bytes_change() {
    // B's translations are keyed by transcript segment index, so the hook must
    // run when a pull replaces transcript.json and at no other time, whether B is
    // answering a peer's push or pulling itself.
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    let meeting = MeetingId::new();
    let v1 = br#"[{"v":1}]"#;
    seed_processed(
        root_a,
        meeting,
        v1,
        b"# Summary v1",
        "host-a",
        "2026-06-30T10:00:00Z",
    )
    .await;
    MeetingFolder::ensure(root_b, meeting).expect("ensure folder b");
    let meeting_b = root_b.join(meeting.0.to_string());
    let translations = std::collections::HashMap::from([(0, "Hola".to_string())]);

    let (a, b) = paired_engines(root_a, root_b).await;
    let replaced = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = Arc::clone(&replaced);
    let hook_dir = meeting_b.clone();
    b.set_transcript_hook(move |id| {
        persistence::clear_translations(&hook_dir).expect("clear translations");
        seen.lock().expect("hook log").push(id);
    });

    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("push v1 a -> b");
    assert_eq!(*replaced.lock().expect("hook log"), [meeting]);
    persistence::merge_translations(&meeting_b, "Spanish", &translations).expect("translate");

    // Only the summary is newer: the transcript bytes are unchanged.
    std::fs::write(
        root_a.join(meeting.0.to_string()).join("summary.md"),
        b"# Summary v2",
    )
    .expect("rewrite summary");
    persistence::meeting_ops::apply_processing_lifecycle(
        root_a,
        meeting,
        ProcessingLifecycle::Processed {
            processed_by: HostRef("host-a".to_string()),
            at: "2026-06-30T11:00:00Z".to_string(),
        },
    )
    .await
    .expect("reprocess to T2");
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("push summary a -> b");
    assert_eq!(
        read_artifact(root_b, meeting, "summary.md"),
        b"# Summary v2"
    );
    assert_eq!(*replaced.lock().expect("hook log"), [meeting]);
    assert!(
        meeting_b.join("translations.json").exists(),
        "an unchanged transcript must keep its translations"
    );

    // A newer transcript, pulled by B itself.
    std::fs::write(
        root_a.join(meeting.0.to_string()).join("transcript.json"),
        br#"[{"v":2}]"#,
    )
    .expect("rewrite transcript");
    persistence::meeting_ops::apply_processing_lifecycle(
        root_a,
        meeting,
        ProcessingLifecycle::Processed {
            processed_by: HostRef("host-a".to_string()),
            at: "2026-06-30T12:00:00Z".to_string(),
        },
    )
    .await
    .expect("reprocess to T3");
    b.sync_artifacts(direct_addr(&a), meeting)
        .await
        .expect("pull transcript b <- a");
    assert_eq!(*replaced.lock().expect("hook log"), [meeting, meeting]);
    assert!(
        !meeting_b.join("translations.json").exists(),
        "a replaced transcript must drop its translations"
    );

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}

/// The speaker label of each row in a device's `transcript.json`.
fn row_speakers(root: &Path, id: MeetingId) -> Vec<String> {
    let rows: Vec<Segment> = serde_json::from_slice(&read_artifact(root, id, "transcript.json"))
        .expect("transcript.json parses as segments");
    rows.into_iter().filter_map(|r| r.speaker_id).collect()
}

/// Rewrite a device's transcript with one row per entry of `speakers`, and set the
/// matching speaker count and names in its metadata, as a user edit does.
fn edit_speakers(root: &Path, id: MeetingId, speakers: &[&str], names: &[(&str, &str)]) {
    let rows: Vec<Segment> = speakers
        .iter()
        .zip(0u64..)
        .map(|(speaker, n)| Segment {
            start_ms: n * 1000,
            end_ms: n * 1000 + 900,
            text: format!("row {n}"),
            speaker_id: Some(speaker.to_string()),
            confidence: None,
            words: Vec::new(),
            shared_speakers: Vec::new(),
            asr: None,
        })
        .collect();
    persistence::write_speaker_labels(&root.join(id.0.to_string()), &rows)
        .expect("write speaker labels");

    let count = speakers.iter().collect::<BTreeSet<_>>().len() as u32;
    let names: BTreeMap<String, String> = names
        .iter()
        .map(|(label, name)| (label.to_string(), name.to_string()))
        .collect();
    persistence::meeting_ops::update_metadata(root, id, |meta| {
        meta.speaker_count = count;
        meta.speaker_names = names.clone();
    })
    .expect("update metadata");
    persistence::meeting_ops::meta_crdt::edit_meta_ydoc(root, id, |doc| {
        persistence::meeting_ops::meta_crdt::set_speaker_count(doc, count);
        persistence::meeting_ops::meta_crdt::set_speaker_names(doc, &names);
    })
    .expect("edit meta ydoc");
}

/// Assert a device's transcript rows, speaker count and speaker names.
fn assert_speakers(root: &Path, id: MeetingId, speakers: &[&str], names: &[(&str, &str)]) {
    assert_eq!(row_speakers(root, id), speakers, "rows under {root:?}");
    let meta =
        notes_crdt::read_metadata(&root.join(id.0.to_string())).expect("read meeting metadata");
    let count = speakers.iter().collect::<BTreeSet<_>>().len() as u32;
    assert_eq!(meta.speaker_count, count, "speaker count under {root:?}");
    let expected: BTreeMap<String, String> = names
        .iter()
        .map(|(label, name)| (label.to_string(), name.to_string()))
        .collect();
    assert_eq!(meta.speaker_names, expected, "speaker names under {root:?}");
}

#[tokio::test]
async fn speaker_edits_on_either_device_replace_older_copies() {
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();

    // A processed the meeting; B has only the folder.
    let meeting = MeetingId::new();
    let processed_at = "2026-06-30T10:00:00Z";
    seed_processed(root_a, meeting, b"[]", b"# Summary", "host-a", processed_at).await;
    let meta = notes_crdt::read_metadata(&root_a.join(meeting.0.to_string())).expect("read a meta");
    notes_crdt::meta_crdt::initialise_notes_with_meta(root_a, meeting, None, "", &meta)
        .expect("seed notes on a");
    edit_speakers(root_a, meeting, &["A", "A"], &[("A", "Alice")]);
    MeetingFolder::ensure(root_b, meeting).expect("ensure folder b");

    let (a, b) = paired_engines(root_a, root_b).await;
    a.sync_notes(direct_addr(&b), meeting)
        .await
        .expect("sync notes a -> b");
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("sync artifacts a -> b");
    assert_speakers(root_b, meeting, &["A", "A"], &[("A", "Alice")]);
    // A pulled file carries the time its bytes were produced.
    let pulled_at = std::fs::metadata(root_b.join(meeting.0.to_string()).join("transcript.json"))
        .and_then(|m| m.modified())
        .expect("mtime of b's transcript");
    assert!(
        pulled_at < std::time::SystemTime::now() - std::time::Duration::from_secs(60),
        "B's pulled transcript must be dated by its producer, not by the download"
    );

    // B moves a row to a second speaker. The older holder initiates.
    let b_names = [("A", "Alice"), ("B", "Bob")];
    edit_speakers(root_b, meeting, &["A", "B"], &b_names);
    a.sync_notes(direct_addr(&b), meeting)
        .await
        .expect("sync b's metadata");
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("sync b's rows");
    assert_speakers(root_a, meeting, &["A", "B"], &b_names);
    assert_speakers(root_b, meeting, &["A", "B"], &b_names);

    // Then A edits, and its copy replaces B's.
    let a_names = [("B", "Bea"), ("C", "Cam")];
    edit_speakers(root_a, meeting, &["C", "B"], &a_names);
    b.sync_notes(direct_addr(&a), meeting)
        .await
        .expect("sync a's metadata");
    b.sync_artifacts(direct_addr(&a), meeting)
        .await
        .expect("sync a's rows");
    assert_speakers(root_a, meeting, &["C", "B"], &a_names);
    assert_speakers(root_b, meeting, &["C", "B"], &a_names);

    // Syncing again, from either side, changes nothing.
    let settled = read_artifact(root_a, meeting, "transcript.json");
    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("resync a -> b");
    b.sync_artifacts(direct_addr(&a), meeting)
        .await
        .expect("resync b -> a");
    assert_eq!(read_artifact(root_a, meeting, "transcript.json"), settled);
    assert_eq!(read_artifact(root_b, meeting, "transcript.json"), settled);

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}
