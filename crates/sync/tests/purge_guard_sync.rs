//! A meeting purged on a device stays absent when a paired peer that still holds
//! it pushes its notes, media and artifacts.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use iroh::EndpointAddr;
use minutist_common::{HostRef, MeetingId, ProcessingLifecycle};
use notes_crdt::{MeetingFolder, NotesStore};
use serde_json::json;
use sync::blobs::NoPurge;
use sync::identity::DeviceIdentity;
use sync::ContentKey;
use sync::SyncEngine;

/// Loopback `EndpointAddr` for `engine`.
fn direct_addr(engine: &SyncEngine) -> EndpointAddr {
    let mut addr = EndpointAddr::new(engine.endpoint_id());
    for sock in engine.bound_sockets() {
        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), sock.port());
        addr = addr.with_ip_addr(loopback);
    }
    addr
}

#[tokio::test]
async fn a_purged_meeting_is_not_resurrected_by_any_per_meeting_sync() {
    let dir_a = tempfile::TempDir::new().expect("tempdir a");
    let dir_b = tempfile::TempDir::new().expect("tempdir b");
    let root_a = dir_a.path();
    let root_b = dir_b.path();
    let meeting = MeetingId::new();

    // A holds notes, audio, a transcript and a summary it produced.
    MeetingFolder::ensure(root_a, meeting).expect("ensure a");
    let doc = json!({
        "type": "doc",
        "content": [
            { "type": "paragraph", "content": [{ "type": "text", "text": "purged on B" }] }
        ]
    });
    NotesStore::save(root_a, meeting, &doc, "purged on B").expect("seed notes");
    let folder_a = root_a.join(meeting.0.to_string());
    std::fs::write(folder_a.join("audio.opus"), b"OggS-fake-opus").expect("write audio");
    std::fs::write(folder_a.join("transcript.json"), b"[]").expect("write transcript");
    std::fs::write(folder_a.join("summary.md"), b"# Summary").expect("write summary");
    persistence::meeting_ops::apply_processing_lifecycle(
        root_a,
        meeting,
        ProcessingLifecycle::Processed {
            processed_by: HostRef("host-a".to_string()),
            at: "2026-06-30T10:00:00Z".to_string(),
        },
    )
    .await
    .expect("set Processed");

    let id_a = DeviceIdentity::load_or_generate(root_a).expect("identity a");
    let id_b = DeviceIdentity::load_or_generate(root_b).expect("identity b");
    let a = SyncEngine::start_direct(
        id_a,
        Some(ContentKey::for_tests()),
        root_a.to_path_buf(),
        Arc::new(NoPurge),
    )
    .await
    .expect("engine a");
    let b = SyncEngine::start_direct(
        id_b,
        Some(ContentKey::for_tests()),
        root_b.to_path_buf(),
        Arc::new(move |id: MeetingId| id == meeting),
    )
    .await
    .expect("engine b");
    a.add_peer(direct_addr(&b));
    b.add_peer(direct_addr(&a));

    let folder_b = root_b.join(meeting.0.to_string());

    a.sync_notes(direct_addr(&b), meeting)
        .await
        .expect("sync notes a -> b");
    assert!(
        !folder_b.exists(),
        "notes sync resurrected a purged meeting"
    );

    a.sync_media(direct_addr(&b), meeting)
        .await
        .expect("sync media a -> b");
    assert!(
        !folder_b.exists(),
        "media sync resurrected a purged meeting"
    );

    a.sync_artifacts(direct_addr(&b), meeting)
        .await
        .expect("sync artifacts a -> b");
    assert!(
        !folder_b.exists(),
        "artifacts sync resurrected a purged meeting"
    );

    a.shutdown().await.expect("shutdown a");
    b.shutdown().await.expect("shutdown b");
}
