//! Unit tests for `model-registry`.
//!
//! Test 1: manifest parses cleanly from fixture JSON.
//! Test 2: `list_models` returns `Missing` on empty cache; `Available` after
//!         files with correct SHA are placed.
//! Test 3: `ensure` returns the per-model cache directory when files exist
//!         and hashes match.
//! Test 4: `ensure` returns `AppError::ModelDownload` on SHA mismatch.
//! Test 5: two concurrent `ensure(same_id)` calls download once; both get
//!         the same `Ok(PathBuf)` (wiremock mock endpoint).
//! Test 6: two concurrent `ensure(same_id)` calls where the download fails;
//!         BOTH callers observe the owner's real `AppError::ModelDownload`,
//!         not a fabricated `ModelNotFound`.
//! Test 7: a multi-file entry reports aggregate (not per-file) progress and a
//!         terminal event that reaches the total.

use std::path::PathBuf;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use tokio::sync::broadcast;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use minutist_common::{
    AppError, AppEvent, ModelFileEntry, ModelId, ModelKind, ModelManifestEntry, ModelPurpose,
    ModelStatusState,
};

use crate::manifest::parse_manifest;
use crate::registry::ModelRegistry;

// -----------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------

const FIXTURE_MANIFEST: &[u8] = br#"{
    "version": 1,
    "models": [
        {
            "id": "test-model-q8_0",
            "kind": "asr",
            "display_name": "Test Model Q8_0",
            "license": "apache-2.0",
            "total_size_bytes": 20,
            "files": [
                {
                    "filename": "model.bin",
                    "url": "http://example.com/model.bin",
                    "size": 20,
                    "sha256": "placeholder"
                }
            ]
        }
    ]
}"#;

fn make_file_content() -> Vec<u8> {
    b"hello fixture world!".to_vec()
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    format!("{:x}", h.finalize())
}

/// Build a single-file `ModelManifestEntry` pointing at `url` with the
/// SHA of `content`.
fn make_entry(id: &str, filename: &str, url: &str, content: &[u8]) -> ModelManifestEntry {
    let size = content.len() as u64;
    ModelManifestEntry {
        id: ModelId(id.to_string()),
        kind: ModelKind::Asr,
        purpose: None,
        runtime: None,
        languages: Vec::new(),
        gpu_memory_bytes: None,
        display_name: "Test".into(),
        license: "apache-2.0".into(),
        total_size_bytes: size,
        files: vec![ModelFileEntry {
            filename: filename.to_string(),
            url: url.to_string(),
            size,
            sha256: sha256_hex(content),
        }],
    }
}

fn registry_with_entry(cache_root: PathBuf, entry: ModelManifestEntry) -> ModelRegistry {
    let (tx, _rx) = broadcast::channel(64);
    ModelRegistry::new(cache_root, vec![entry], tx).expect("registry")
}

#[test]
fn wrong_size_model_is_missing_even_with_a_complete_legacy_projector() {
    let dir = tempfile::tempdir().expect("tempdir");
    let content = make_file_content();
    let entry = make_entry("test-asr", "weights.gguf", "http://unused", &content);
    let model_dir = dir.path().join("asr").join(&entry.id.0);
    std::fs::create_dir_all(&model_dir).expect("model directory");
    std::fs::write(
        model_dir.join("weights.gguf"),
        b"a different, larger legacy model file",
    )
    .expect("legacy weights");
    std::fs::write(model_dir.join("mmproj-old.gguf"), &content).expect("old projector");
    let registry = registry_with_entry(dir.path().to_owned(), entry);
    assert!(matches!(
        registry
            .get_status(&ModelId::from("test-asr"))
            .expect("status")
            .status,
        ModelStatusState::Missing {
            bytes_present: 0,
            ..
        }
    ));
    std::fs::write(model_dir.join("weights.gguf"), &content).expect("current weights");
    assert!(matches!(
        registry
            .get_status(&ModelId::from("test-asr"))
            .expect("status")
            .status,
        ModelStatusState::Available { .. }
    ));
}
// -----------------------------------------------------------------------
// Test 1: manifest parses cleanly
// -----------------------------------------------------------------------

#[test]
fn manifest_parses_cleanly() {
    let entries = parse_manifest(FIXTURE_MANIFEST).expect("parse");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id.0, "test-model-q8_0");
    assert_eq!(entries[0].kind, ModelKind::Asr);
    assert_eq!(entries[0].files.len(), 1);
    assert_eq!(entries[0].files[0].filename, "model.bin");
}

#[test]
fn manifest_rejects_unsupported_version() {
    const FUTURE_VERSION_MANIFEST: &[u8] = br#"{
        "version": 999,
        "models": []
    }"#;
    match parse_manifest(FUTURE_VERSION_MANIFEST) {
        Err(crate::error::Error::UnsupportedManifestVersion { found, supported }) => {
            assert_eq!(found, 999);
            assert_eq!(supported, crate::manifest::SUPPORTED_MANIFEST_VERSION);
        }
        other => panic!("expected UnsupportedManifestVersion, got: {other:?}"),
    }
}

#[test]
fn declared_weights_ignore_leftover_projector_and_require_current_weights() {
    let cache = tempfile::tempdir().expect("tempdir");
    let mut entry = make_entry(
        "current-asr",
        "weights.gguf",
        "http://example.com/weights",
        b"weights",
    );
    entry.runtime = Some(minutist_common::ModelRuntime {
        format: minutist_common::ModelFormat::TranscribeGguf,
        weights: "weights.gguf".into(),
        projector: None,
    });
    let id = entry.id.clone();
    let registry = registry_with_entry(cache.path().to_path_buf(), entry);
    let model_dir = cache.path().join("asr").join(&id.0);
    std::fs::create_dir_all(&model_dir).unwrap();
    let leftover = model_dir.join("mmproj-old.gguf");
    std::fs::write(&leftover, b"obsolete projector").unwrap();
    let declared = registry.model_entry(&id).unwrap();
    assert!(matches!(
        declared.weights_path(&model_dir),
        Err(AppError::ModelLoad { .. })
    ));
    let weights = model_dir.join("weights.gguf");
    std::fs::write(&weights, b"weights").unwrap();
    assert_eq!(declared.weights_path(&model_dir).unwrap(), weights);
    std::fs::remove_file(&weights).unwrap();
    assert!(matches!(
        declared.weights_path(&model_dir),
        Err(AppError::ModelLoad { .. })
    ));
    assert_eq!(std::fs::read(leftover).unwrap(), b"obsolete projector");
}

#[test]
fn manifest_rejects_invalid_or_unlisted_runtime_files() {
    for field in ["weights", "projector"] {
        for filename in [
            "",
            ".",
            "..",
            "../weights.gguf",
            "dir/weights.gguf",
            "dir\\weights.gguf",
            "C:weights.gguf",
            "unlisted.gguf",
        ] {
            let mut manifest: serde_json::Value = serde_json::from_slice(FIXTURE_MANIFEST).unwrap();
            manifest["models"][0]["runtime"] = serde_json::json!({
                "format": "transcribe_gguf", "weights": "model.bin", "projector": null
            });
            manifest["models"][0]["runtime"][field] = filename.into();
            assert!(
                matches!(
                    parse_manifest(&serde_json::to_vec(&manifest).unwrap()),
                    Err(crate::error::Error::InvalidManifest { .. })
                ),
                "{field}={filename:?} must be rejected"
            );
        }
    }
}

#[test]
fn manifest_rejects_duplicate_model_ids_and_purposes() {
    for duplicate_purpose in [false, true] {
        let mut manifest: serde_json::Value = serde_json::from_slice(FIXTURE_MANIFEST).unwrap();
        if duplicate_purpose {
            manifest["models"][0]["purpose"] = "qwen_06b".into();
        }
        let mut duplicate = manifest["models"][0].clone();
        if duplicate_purpose {
            duplicate["id"] = "different-model".into();
        }
        manifest["models"].as_array_mut().unwrap().push(duplicate);
        assert!(matches!(
            parse_manifest(&serde_json::to_vec(&manifest).unwrap()),
            Err(crate::error::Error::InvalidManifest { .. })
        ));
    }
}

// -----------------------------------------------------------------------
// Test 2: list_models — Missing on empty cache; Available after placing files
// -----------------------------------------------------------------------

#[tokio::test]
async fn list_models_missing_then_available() {
    let dir = tempfile::tempdir().expect("tempdir");
    let content = make_file_content();
    let entry = make_entry(
        "test-model-q8_0",
        "model.bin",
        "http://example.com/model.bin",
        &content,
    );
    let registry = registry_with_entry(dir.path().to_path_buf(), entry.clone());

    // Empty cache → Missing.
    let statuses = registry.list_models();
    assert_eq!(statuses.len(), 1);
    assert!(
        matches!(statuses[0].status, ModelStatusState::Missing { .. }),
        "expected Missing, got {:?}",
        statuses[0].status
    );

    // Place the file with the correct SHA.
    let model_dir = dir.path().join("asr").join("test-model-q8_0");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("model.bin"), &content).unwrap();

    // Now list_models should see Available.
    let statuses = registry.list_models();
    assert!(
        matches!(statuses[0].status, ModelStatusState::Available { .. }),
        "expected Available, got {:?}",
        statuses[0].status
    );
}

// -----------------------------------------------------------------------
// Test 3: ensure returns the per-model cache dir when files exist + hash ok
// -----------------------------------------------------------------------

#[tokio::test]
async fn ensure_returns_dir_when_files_present_and_hash_ok() {
    let dir = tempfile::tempdir().expect("tempdir");
    let content = make_file_content();
    let entry = make_entry(
        "test-model-q8_0",
        "model.bin",
        "http://example.com/model.bin",
        &content,
    );
    let model_dir = dir.path().join("asr").join("test-model-q8_0");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("model.bin"), &content).unwrap();

    let registry = registry_with_entry(dir.path().to_path_buf(), entry);
    let result = registry.ensure(&ModelId("test-model-q8_0".into())).await;
    assert!(result.is_ok(), "ensure failed: {:?}", result.err());
    assert_eq!(result.unwrap(), model_dir);
}

// -----------------------------------------------------------------------
// Test 4: ensure returns AppError::ModelDownload on SHA mismatch
// -----------------------------------------------------------------------

#[tokio::test]
async fn ensure_error_on_hash_mismatch_existing_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let correct_content = make_file_content();
    let wrong_content = b"this is not the right file content!";

    // Manifest has the correct SHA but we write the wrong content.
    let entry = make_entry(
        "test-model-q8_0",
        "model.bin",
        "http://example.com/model.bin",
        correct_content.as_slice(),
    );

    let model_dir = dir.path().join("asr").join("test-model-q8_0");
    std::fs::create_dir_all(&model_dir).unwrap();
    // Write wrong content — size matches entry.size so the existing-file
    // fast-path triggers, reads it, and detects the mismatch.
    //
    // We need the on-disk size to equal entry.size (20) so the "file
    // appears complete" branch fires. Make wrong_content the same length.
    let padded: Vec<u8> = wrong_content
        .iter()
        .chain(std::iter::repeat(&b'_'))
        .take(correct_content.len())
        .copied()
        .collect();
    std::fs::write(model_dir.join("model.bin"), &padded).unwrap();

    let registry = registry_with_entry(dir.path().to_path_buf(), entry);
    let result = registry.ensure(&ModelId("test-model-q8_0".into())).await;

    // The registry deletes the bad file and tries to download. Since
    // there's no real server here, it will fail with an Http error —
    // which is still an AppError::ModelDownload. The important thing is
    // that it did NOT return Ok.
    assert!(result.is_err(), "expected error on SHA mismatch, got Ok");
    match result.unwrap_err() {
        AppError::ModelDownload { .. } => {}
        other => panic!("expected ModelDownload, got {other:?}"),
    }
}

// -----------------------------------------------------------------------
// Test 5: in-flight dedup — two concurrent ensure calls download once
// -----------------------------------------------------------------------

#[tokio::test]
async fn in_flight_dedup_downloads_once() {
    let mock_server = MockServer::start().await;
    let content = make_file_content();
    let sha = sha256_hex(&content);

    Mock::given(method("GET"))
        .and(path("/model.bin"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(content.clone()))
        .expect(1) // exactly one real HTTP request
        .mount(&mock_server)
        .await;

    let dir = tempfile::tempdir().expect("tempdir");
    let url = format!("{}/model.bin", mock_server.uri());
    let entry = ModelManifestEntry {
        id: ModelId("test-model-q8_0".into()),
        kind: ModelKind::Asr,
        purpose: None,
        runtime: None,
        languages: Vec::new(),
        gpu_memory_bytes: None,
        display_name: "Test".into(),
        license: "apache-2.0".into(),
        total_size_bytes: content.len() as u64,
        files: vec![ModelFileEntry {
            filename: "model.bin".to_string(),
            url,
            size: content.len() as u64,
            sha256: sha,
        }],
    };

    let (tx, _rx) = broadcast::channel(64);
    let registry =
        Arc::new(ModelRegistry::new(dir.path().to_path_buf(), vec![entry], tx).expect("registry"));

    let id = ModelId("test-model-q8_0".into());
    let reg1 = Arc::clone(&registry);
    let reg2 = Arc::clone(&registry);
    let id1 = id.clone();
    let id2 = id.clone();

    // Launch both tasks concurrently.
    let (r1, r2) = tokio::join!(
        tokio::spawn(async move { reg1.ensure(&id1).await }),
        tokio::spawn(async move { reg2.ensure(&id2).await }),
    );

    let path1 = r1.expect("task1 panic").expect("task1 error");
    let path2 = r2.expect("task2 panic").expect("task2 error");

    // Both should return the same directory.
    assert_eq!(path1, path2);

    // The wiremock expectation of exactly 1 request is verified on drop.
}

// -----------------------------------------------------------------------
// Test 6: in-flight dedup — concurrent failure propagates the OWNER'S
//         real error to the waiter (regression test).
//
// Two concurrent `ensure(same_id)` calls. The single download fails with
// an HTTP 500. The owner converts that to `AppError::ModelDownload`. The
// waiter must adopt that same error verbatim — *not* a fabricated
// `AppError::ModelNotFound` (the previous masking bug at registry.rs:96-103).
// -----------------------------------------------------------------------

#[tokio::test]
async fn in_flight_dedup_propagates_owner_error_on_failure() {
    let mock_server = MockServer::start().await;
    let content = make_file_content();
    let sha = sha256_hex(&content);

    // The download fails server-side. A 500 is not a success status, so the
    // owner returns `Error::Http(..)` → `AppError::ModelDownload`. We allow
    // exactly one request (the single coalesced download); the waiter must
    // not issue its own.
    //
    // The response is delayed so the owner reliably holds the in-flight slot
    // while the second caller registers as a waiter — making the coalescing
    // path deterministic rather than scheduling-dependent.
    Mock::given(method("GET"))
        .and(path("/model.bin"))
        .respond_with(ResponseTemplate::new(500).set_delay(std::time::Duration::from_millis(150)))
        .expect(1)
        .mount(&mock_server)
        .await;

    let dir = tempfile::tempdir().expect("tempdir");
    let url = format!("{}/model.bin", mock_server.uri());
    let entry = ModelManifestEntry {
        id: ModelId("test-model-q8_0".into()),
        kind: ModelKind::Asr,
        purpose: None,
        runtime: None,
        languages: Vec::new(),
        gpu_memory_bytes: None,
        display_name: "Test".into(),
        license: "apache-2.0".into(),
        total_size_bytes: content.len() as u64,
        files: vec![ModelFileEntry {
            filename: "model.bin".to_string(),
            url,
            size: content.len() as u64,
            sha256: sha,
        }],
    };

    let (tx, _rx) = broadcast::channel(64);
    let registry =
        Arc::new(ModelRegistry::new(dir.path().to_path_buf(), vec![entry], tx).expect("registry"));

    let id = ModelId("test-model-q8_0".into());
    let reg1 = Arc::clone(&registry);
    let reg2 = Arc::clone(&registry);
    let id1 = id.clone();
    let id2 = id.clone();

    let (r1, r2) = tokio::join!(
        tokio::spawn(async move { reg1.ensure(&id1).await }),
        tokio::spawn(async move { reg2.ensure(&id2).await }),
    );

    let e1 = r1
        .expect("task1 panic")
        .expect_err("task1 should fail with the download error");
    let e2 = r2
        .expect("task2 panic")
        .expect_err("task2 should fail with the download error");

    // Both callers must observe the owner's real download error. Neither
    // may surface the fabricated `ModelNotFound`.
    for (label, err) in [("task1", &e1), ("task2", &e2)] {
        assert!(
            matches!(err, AppError::ModelDownload { .. }),
            "{label}: expected ModelDownload (owner's real error), got {err:?}"
        );
        assert!(
            !matches!(err, AppError::ModelNotFound { .. }),
            "{label}: waiter masked the owner's error as ModelNotFound"
        );
    }

    // The wiremock expectation of exactly 1 request is verified on drop:
    // single-download coalescing is preserved despite the failure.
}

// -----------------------------------------------------------------------
// Regression guard: the bundled manifest must pin immutable commit SHAs.
//
// The Qwen3-ASR entry originally used `/resolve/main/` — a moving ref. When
// ggml-org re-uploaded the mmproj, its SHA-256 changed, so first-run hash
// verification failed and the download froze at ~95% with no surfaced error.
// Pinning a commit makes the bytes (and thus the recorded hash) immutable.
// -----------------------------------------------------------------------

#[test]
fn bundled_manifest_pins_commit_revisions() {
    const MANIFEST: &str = include_str!("../../../resources/models.json");
    let entries = parse_manifest(MANIFEST.as_bytes()).expect("bundled manifest parses");
    assert!(!entries.is_empty(), "bundled manifest is empty");

    for entry in &entries {
        for file in &entry.files {
            // Only Hugging Face `resolve` URLs carry a revision segment.
            if let Some(rest) = file.url.split("/resolve/").nth(1) {
                let rev = rest.split('/').next().unwrap_or("");
                assert!(
                    rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit()),
                    "{}: file {} must pin a 40-hex commit (not a moving ref like \
                     `main`); got revision {rev:?}",
                    entry.id.0,
                    file.filename,
                );
            }
        }
    }
}

// -----------------------------------------------------------------------
// Test 7: multi-file entry reports AGGREGATE progress, not per-file.
//
// A two-file model (mirroring the ASR gguf + mmproj pair) must drive a
// single monotonic bar: every `ModelDownloadProgress` carries the aggregate
// byte total (sum of both files, not either file's individual size), the
// reported `bytes_done` never goes backwards (no reset between files), and a
// terminal event lands exactly on the total so the UI's completion check
// (`bytes_done >= bytes_total`) fires deterministically rather than relying
// on a throttled per-chunk emit happening to coincide with the last byte.
// -----------------------------------------------------------------------

#[tokio::test]
async fn multi_file_entry_reports_aggregate_progress() {
    let mock_server = MockServer::start().await;
    let file_a = b"first file contents -- the gguf stand-in".to_vec();
    let file_b = b"second file -- the mmproj stand-in".to_vec();
    let grand_total = (file_a.len() + file_b.len()) as u64;

    Mock::given(method("GET"))
        .and(path("/a.gguf"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(file_a.clone()))
        .mount(&mock_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/b.gguf"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(file_b.clone()))
        .mount(&mock_server)
        .await;

    let dir = tempfile::tempdir().expect("tempdir");
    let entry = ModelManifestEntry {
        id: ModelId("multi-file-model".into()),
        kind: ModelKind::Asr,
        purpose: None,
        runtime: None,
        languages: Vec::new(),
        gpu_memory_bytes: None,
        display_name: "Multi".into(),
        license: "apache-2.0".into(),
        total_size_bytes: grand_total,
        files: vec![
            ModelFileEntry {
                filename: "a.gguf".into(),
                url: format!("{}/a.gguf", mock_server.uri()),
                size: file_a.len() as u64,
                sha256: sha256_hex(&file_a),
            },
            ModelFileEntry {
                filename: "b.gguf".into(),
                url: format!("{}/b.gguf", mock_server.uri()),
                size: file_b.len() as u64,
                sha256: sha256_hex(&file_b),
            },
        ],
    };

    let (tx, mut rx) = broadcast::channel(64);
    let registry = ModelRegistry::new(dir.path().to_path_buf(), vec![entry], tx).expect("registry");

    registry
        .ensure(&ModelId("multi-file-model".into()))
        .await
        .expect("ensure should succeed");

    // Drain every progress event emitted during the download.
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if let AppEvent::ModelDownloadProgress {
            bytes_done,
            bytes_total,
            ..
        } = ev
        {
            events.push((bytes_done, bytes_total));
        }
    }

    assert!(!events.is_empty(), "no progress events were emitted");

    // Every event reports the AGGREGATE total — never a single file's size.
    for (done, total) in &events {
        assert_eq!(
            *total,
            Some(grand_total),
            "progress total must be the aggregate {grand_total}, got {total:?}"
        );
        assert!(
            *done <= grand_total,
            "bytes_done {done} exceeded the aggregate total {grand_total}"
        );
    }

    // Monotonic non-decreasing — the bar must not reset between files.
    for w in events.windows(2) {
        assert!(
            w[1].0 >= w[0].0,
            "progress went backwards: {} -> {}",
            w[0].0,
            w[1].0
        );
    }

    // A terminal event lands exactly on the total.
    assert_eq!(
        events.last().map(|(done, _)| *done),
        Some(grand_total),
        "final progress event must reach the aggregate total"
    );
}

// -----------------------------------------------------------------------
// Test 8: verify_file_hash streams the file rather than buffering it whole,
// and still produces the correct digest.
// -----------------------------------------------------------------------

#[tokio::test]
async fn verify_file_hash_matches_known_digest() {
    use crate::registry::verify_file_hash;

    let dir = tempfile::tempdir().expect("tempdir");
    // Larger than one hash chunk so the chunked read loop actually iterates
    // more than once.
    let content: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
    let expected = sha256_hex(&content);

    let path = dir.path().join("streamed.bin");
    tokio::fs::write(&path, &content).await.expect("write");

    assert!(
        verify_file_hash(&path, &expected)
            .await
            .expect("hashing should succeed"),
        "digest of the file's actual contents must match"
    );
    assert!(
        !verify_file_hash(
            &path,
            "0000000000000000000000000000000000000000000000000000000000000000"
        )
        .await
        .expect("hashing should succeed"),
        "a wrong expected digest must not match"
    );
}

#[tokio::test]
async fn verify_file_hash_missing_file_is_false_not_error() {
    use crate::registry::verify_file_hash;

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("does-not-exist.bin");

    assert!(!verify_file_hash(&path, "anything")
        .await
        .expect("missing file should be Ok(false), not an error"));
}

// -----------------------------------------------------------------------
// Test 9: A3's Parakeet GGUF entry is pinned with its verified metadata.
// -----------------------------------------------------------------------

#[tokio::test]
#[ignore = "requires MINUTIST_TC_PARAKEET_PATH pointing to the 739 MB model file"]
async fn bundled_parakeet_gguf_hash_matches_pinned_manifest() {
    use crate::registry::verify_file_hash;

    let entry = minutist_common::model_for_purpose(minutist_common::ModelPurpose::ParakeetTdtV3);
    let path = std::env::var("MINUTIST_TC_PARAKEET_PATH")
        .expect("MINUTIST_TC_PARAKEET_PATH must point to the pinned GGUF");

    assert!(
        verify_file_hash(std::path::Path::new(&path), &entry.files[0].sha256)
            .await
            .expect("hashing the pinned GGUF should succeed"),
        "the local GGUF must match the manifest's pinned SHA-256"
    );
}

// -----------------------------------------------------------------------
// Test 10: the one-time legacy Parakeet cleanup is explicit and scoped.
// -----------------------------------------------------------------------

#[tokio::test]
async fn legacy_parakeet_cleanup_is_inert_while_manifest_entry_is_active() {
    let dir = tempfile::tempdir().expect("tempdir");
    let legacy_dir = dir.path().join("asr").join("parakeet-tdt-0.6b-v3-int8");
    tokio::fs::create_dir_all(&legacy_dir)
        .await
        .expect("create legacy cache");
    let sentinel = legacy_dir.join("encoder.int8.onnx");
    tokio::fs::write(&sentinel, b"legacy model")
        .await
        .expect("seed legacy cache");

    let registry = registry_with_entry(
        dir.path().to_path_buf(),
        make_entry(
            "parakeet-tdt-0.6b-v3-int8",
            "encoder.int8.onnx",
            "http://example.com/encoder.int8.onnx",
            b"legacy model",
        ),
    );

    assert!(!registry
        .remove_superseded_parakeet_int8_cache()
        .await
        .expect("active legacy entry keeps its cache"));
    assert!(
        sentinel.exists(),
        "active model cache must remain untouched"
    );
}

#[tokio::test]
async fn legacy_parakeet_cleanup_removes_only_the_superseded_cache() {
    let dir = tempfile::tempdir().expect("tempdir");
    let legacy_dir = dir.path().join("asr").join("parakeet-tdt-0.6b-v3-int8");
    let retained_dir = dir.path().join("asr").join("other-asr-model");
    tokio::fs::create_dir_all(&legacy_dir)
        .await
        .expect("create legacy cache");
    tokio::fs::create_dir_all(&retained_dir)
        .await
        .expect("create retained cache");
    tokio::fs::write(legacy_dir.join("encoder.int8.onnx"), b"legacy model")
        .await
        .expect("seed legacy cache");
    let retained_file = retained_dir.join("model.gguf");
    tokio::fs::write(&retained_file, b"current model")
        .await
        .expect("seed retained cache");

    let registry = registry_with_entry(
        dir.path().to_path_buf(),
        make_entry(
            "other-asr-model",
            "model.gguf",
            "http://example.com/model.gguf",
            b"current model",
        ),
    );

    assert!(registry
        .remove_superseded_parakeet_int8_cache()
        .await
        .expect("inactive legacy cache removal succeeds"));
    assert!(!legacy_dir.exists(), "only the legacy cache is removed");
    assert!(
        retained_file.exists(),
        "an unrelated model cache must remain untouched"
    );
}

#[tokio::test]
async fn retired_asr_models_refuse_new_downloads_but_keep_local_installs() {
    let mock_server = MockServer::start().await;
    let content = make_file_content();
    Mock::given(method("GET"))
        .and(path("/model.bin"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(content.clone()))
        .expect(0)
        .mount(&mock_server)
        .await;
    let url = format!("{}/model.bin", mock_server.uri());

    for (id, purpose) in [
        ("qwen3-asr-0.6b-q8_0", Some(ModelPurpose::Qwen06b)),
        ("qwen3-asr-1.7b-q8_0", Some(ModelPurpose::Qwen17b)),
        (
            "parakeet-tdt-0.6b-v3-q8_0",
            Some(ModelPurpose::ParakeetTdtV3),
        ),
        // The superseded sherpa-onnx build carries no purpose — matched by id.
        ("parakeet-tdt-0.6b-v3-int8", None),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut entry = make_entry(id, "model.bin", &url, &content);
        entry.purpose = purpose;
        let registry = registry_with_entry(dir.path().to_path_buf(), entry);

        let err = registry
            .ensure(&ModelId::from(id))
            .await
            .expect_err("a retired ASR model must never download");
        assert!(
            matches!(err, AppError::Unsupported { .. }),
            "{id}: expected an Unsupported refusal, got {err:?}"
        );
    }

    // An already-installed legacy model keeps resolving from the cache.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut entry = make_entry("qwen3-asr-0.6b-q8_0", "model.bin", &url, &content);
    entry.purpose = Some(ModelPurpose::Qwen06b);
    let model_dir = dir.path().join("asr").join("qwen3-asr-0.6b-q8_0");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("model.bin"), &content).unwrap();
    let registry = registry_with_entry(dir.path().to_path_buf(), entry);
    let resolved = registry
        .ensure(&ModelId::from("qwen3-asr-0.6b-q8_0"))
        .await
        .expect("an installed legacy model must still resolve locally");
    assert_eq!(resolved, model_dir);
}
