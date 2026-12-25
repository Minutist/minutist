//! Manual correction of a saved transcript's speaker labels.

use std::collections::BTreeSet;

use minutist_common::{AppError, AppEvent, AppResult, MeetingId, MeetingListEntry, Segment};
use persistence::MeetingIndex;

use crate::Orchestrator;

impl Orchestrator {
    /// Move the transcript row spanning `[start_ms, end_ms]` to `speaker`, or to
    /// a new speaker with the next free letter when `speaker` is `None`.
    ///
    /// Speaker names, the diarizer descriptor and stored voiceprints are left as
    /// they are.
    ///
    /// # Errors
    ///
    /// `AppError::InvalidInput` if a recording or another offline op holds the
    /// recorder, no row matches both times, or `speaker` labels no row of the
    /// meeting.
    pub async fn set_segment_speaker(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        start_ms: u64,
        end_ms: u64,
        speaker: Option<String>,
    ) -> AppResult<()> {
        // The claim `reprocess` takes, so neither can overwrite the other.
        self.claim_offline(meeting_id).await?;
        let result = self
            .set_segment_speaker_claimed(index, meeting_id, start_ms, end_ms, speaker)
            .await;
        self.release_offline().await;
        result
    }

    async fn set_segment_speaker_claimed(
        &self,
        index: &MeetingIndex,
        meeting_id: MeetingId,
        start_ms: u64,
        end_ms: u64,
        speaker: Option<String>,
    ) -> AppResult<()> {
        let root = self.persistence_root.clone();
        let entry = tokio::task::spawn_blocking(move || -> AppResult<MeetingListEntry> {
            let meeting_dir = root.join(meeting_id.0.to_string());
            let mut segments = persistence::read_transcript(&meeting_dir)?;
            let row = segments
                .iter()
                .position(|s| s.start_ms == start_ms && s.end_ms == end_ms)
                .ok_or_else(|| AppError::InvalidInput {
                    context: format!("no transcript row spans {start_ms}-{end_ms} ms"),
                })?;
            let label = match speaker {
                Some(label) => {
                    if !segments.iter().any(|s| s.speaker_id.as_ref() == Some(&label)) {
                        return Err(AppError::InvalidInput {
                            context: format!("unknown speaker label {label:?}"),
                        });
                    }
                    label
                }
                None => {
                    let meta = persistence::read_metadata(&meeting_dir)?;
                    next_free_label(&segments, |l| meta.speaker_names.contains_key(l))?
                }
            };
            segments[row].shared_speakers.retain(|l| *l != label);
            segments[row].speaker_id = Some(label);
            let speaker_count = segments
                .iter()
                .filter_map(|s| s.speaker_id.as_deref())
                .collect::<BTreeSet<_>>()
                .len() as u32;

            persistence::write_speaker_labels(&meeting_dir, &segments)?;
            persistence::meeting_ops::update_metadata(&root, meeting_id, |meta| {
                meta.speaker_count = speaker_count;
            })?;
            persistence::meeting_ops::meta_crdt::edit_meta_ydoc(&root, meeting_id, |doc| {
                persistence::meeting_ops::meta_crdt::set_speaker_count(doc, speaker_count);
            })?;
            Ok(persistence::meeting_ops::list_entry_from(&meeting_dir)?)
        })
        .await
        .map_err(|e| AppError::Internal {
            context: format!("set_segment_speaker join failed: {e}"),
        })??;

        index.upsert(&entry).await?;
        self.emit(AppEvent::SpeakerLabelsChanged {
            meeting_id,
            speaker_count: entry.speaker_count,
        });
        Ok(())
    }
}

/// The first letter that no row carries and `is_named` does not claim, so a new
/// speaker never inherits an earlier speaker's name.
fn next_free_label(segments: &[Segment], is_named: impl Fn(&str) -> bool) -> AppResult<String> {
    let used: BTreeSet<&str> = segments
        .iter()
        .flat_map(|s| s.speaker_id.iter().chain(&s.shared_speakers))
        .map(String::as_str)
        .collect();
    ('A'..='Z')
        .map(String::from)
        .find(|l| !used.contains(l.as_str()) && !is_named(l))
        .ok_or_else(|| AppError::InvalidInput {
            context: "no free speaker letter left".to_string(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{build_meeting, test_orchestrator};

    fn row(start_ms: u64, label: &str, shared: &[&str]) -> Segment {
        Segment {
            start_ms,
            end_ms: start_ms + 1000,
            text: "test".into(),
            speaker_id: Some(label.into()),
            confidence: None,
            words: Vec::new(),
            shared_speakers: shared.iter().map(|s| (*s).into()).collect(),
            asr: None,
        }
    }

    async fn setup() -> (tempfile::TempDir, Orchestrator, MeetingIndex, MeetingId) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let id = build_meeting(
            dir.path(),
            "Sync",
            &vec![0.0; 16_000],
            &[row(0, "A", &[]), row(1000, "B", &["A"])],
            &[("A", "Alice"), ("C", "Carol")],
        );
        let orch = test_orchestrator(dir.path().to_path_buf());
        let index = MeetingIndex::open(":memory:").await.expect("index");
        (dir, orch, index, id)
    }

    fn read(dir: &tempfile::TempDir, id: MeetingId) -> (Vec<Segment>, minutist_common::MeetingMeta) {
        let folder = dir.path().join(id.0.to_string());
        (
            persistence::read_transcript(&folder).expect("transcript"),
            persistence::read_metadata(&folder).expect("metadata"),
        )
    }

    #[tokio::test]
    async fn moves_a_row_to_an_existing_speaker() {
        let (dir, orch, index, id) = setup().await;
        orch.set_segment_speaker(&index, id, 1000, 2000, Some("A".into()))
            .await
            .expect("move");

        let (segments, meta) = read(&dir, id);
        assert_eq!(segments[1].speaker_id.as_deref(), Some("A"));
        assert!(segments[1].shared_speakers.is_empty());
        assert_eq!(meta.speaker_count, 1);
        assert_eq!(meta.speaker_names.get("A").map(String::as_str), Some("Alice"));
        assert_eq!(index.list_meetings().await.expect("list")[0].speaker_count, 1);
    }

    #[tokio::test]
    async fn new_speaker_takes_a_letter_without_a_row_or_name() {
        let (dir, orch, index, id) = setup().await;
        orch.set_segment_speaker(&index, id, 0, 1000, None)
            .await
            .expect("move");

        let (segments, meta) = read(&dir, id);
        // A is named and still shared on another row, B is in use, C is named.
        assert_eq!(segments[0].speaker_id.as_deref(), Some("D"));
        assert_eq!(meta.speaker_count, 2);
        assert_eq!(meta.speaker_names.len(), 2);
    }

    #[tokio::test]
    async fn rejects_an_unknown_row_or_label() {
        let (dir, orch, index, id) = setup().await;
        for (end_ms, label) in [(1999, "A"), (2000, "Z")] {
            let result = orch
                .set_segment_speaker(&index, id, 1000, end_ms, Some(label.into()))
                .await;
            assert!(matches!(result, Err(AppError::InvalidInput { .. })));
        }
        assert_eq!(read(&dir, id).0[1].speaker_id.as_deref(), Some("B"));
    }

    #[tokio::test]
    async fn refused_while_an_offline_pass_holds_the_claim() {
        let (dir, orch, index, id) = setup().await;
        orch.claim_offline(id).await.expect("claim");
        let result = orch
            .set_segment_speaker(&index, id, 1000, 2000, Some("A".into()))
            .await;
        assert!(matches!(result, Err(AppError::InvalidInput { .. })));
        assert_eq!(read(&dir, id).0[1].speaker_id.as_deref(), Some("B"));
    }
}
