//! Readers for a meeting folder — the Phase-4 read surface.
//!
//! These are deliberately **synchronous** (blocking) `std::fs` reads. Callers
//! that run inside an async context drive them via
//! `tokio::task::spawn_blocking` (the orchestrator and `ipc-bridge` own that
//! decision — see `architecture/cross-cutting.md` "Threading model"). Keeping
//! the readers as plain sync fns means they have no runtime dependency and can
//! be unit-tested without a tokio reactor.
//!
//! All four readers take an explicit `meeting_dir` (the `{root}/{uuid}/`
//! path), so a caller that already holds a `notes_crdt::MeetingFolder` passes
//! `folder.path()` and a caller that resolved the path some other way (e.g.
//! the index, or `rebuild_from_disk`) passes it directly.
//!
//! # Graduated Opus decoder
//!
//! [`read_audio_pcm`] is the public form of the Opus decoder that previously
//! lived only in the crate's test code. It returns the **pause-INCLUDING**
//! 16 kHz mono f32 buffer — i.e. the silent frames written for pause gaps are
//! present in the output, so the decoded buffer's duration equals wall-clock
//! recording duration. This is the buffer Phase 6 diarization and Phase 4
//! re-transcribe consume; sourcing audio through this reader is why `diarizer`
//! need not depend on `persistence` (the orchestrator reads the PCM and hands
//! it to the `Diarizer` trait).

use std::path::Path;

use audiopus::coder::Decoder;
use audiopus::{Channels, SampleRate};
use minutist_common::{AppResult, MeetingMeta, MeetingState, NoteBlock, NotesDocument, Segment};
use notes_crdt::{note_blocks_from_json, NotesStore};
use ogg::PacketReader;

use crate::error::Error;

/// Maximum number of mono samples a single Opus packet can decode to at any
/// supported frame size (120 ms at 48 kHz = 5760). 16 kHz frames are far
/// smaller, but the decoder needs a buffer sized for the worst case.
const MAX_FRAME_SAMPLES: usize = 5760;

/// The Opus codec's fixed internal sample rate. The `OpusHead` `pre_skip` field
/// is always expressed at this rate (RFC 7845 §5.1).
const OPUS_INTERNAL_RATE_HZ: u64 = 48_000;

/// The decoder's output sample rate (16 kHz mono — workspace standard). Used to
/// scale the 48 kHz `pre_skip` count into output samples.
const SAMPLE_RATE_OUT_HZ: u64 = 16_000;

/// Read and deserialise `metadata.json` from a meeting folder.
///
/// Blocking `std::fs` read; deserialises with `serde_json`.
pub fn read_metadata(meeting_dir: &Path) -> AppResult<MeetingMeta> {
    Ok(read_metadata_inner(meeting_dir)?)
}

/// `read_metadata` in this crate's own error namespace, for the index /
/// meeting-ops callers that already work in `crate::Error`. Delegates to the
/// lifted [`notes_crdt::read_metadata`] (the deserialise now lives in the leaf so
/// the guarded RMW and the mobile path share it), mapping its error into
/// `crate::Error` via the existing `From<notes_crdt::Error>`.
pub(crate) fn read_metadata_inner(meeting_dir: &Path) -> Result<MeetingMeta, Error> {
    Ok(notes_crdt::read_metadata(meeting_dir)?)
}

/// Read and deserialise `transcript.json` from a meeting folder.
///
/// Returns an empty `Vec` when `transcript.json` is absent — a zero-segment
/// meeting writes no transcript file (see [`crate::TranscriptWriter`]), so an
/// absent file is a legitimate empty transcript, not an error.
pub fn read_transcript(meeting_dir: &Path) -> AppResult<Vec<Segment>> {
    Ok(read_transcript_inner(meeting_dir)?)
}

/// `read_transcript` in this crate's own error namespace.
pub(crate) fn read_transcript_inner(meeting_dir: &Path) -> Result<Vec<Segment>, Error> {
    let path = meeting_dir.join("transcript.json");
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(e)),
    };
    let segments: Vec<Segment> = serde_json::from_slice(&bytes).map_err(Error::Serialise)?;
    Ok(segments)
}

/// The result of decoding a meeting's audio file — the PCM buffer plus the
/// decode's completeness verdict.
///
/// `truncated` is `true` when the decoder recovered only a **prefix** of the
/// recording: the stream ended without its final EOS-flagged page (a crash or
/// force-quit mid-write), or a CRC/page-level damage error surfaced after real
/// audio had already decoded. In both cases everything decoded up to that
/// point is kept (ffmpeg's demuxer tolerates exactly this), but the caller
/// must treat the buffer as a partial recording — [`read_audio_pcm`] persists
/// an `audio.incomplete` marker beside the audio file and
/// [`read_meeting_state`] surfaces the flag on [`MeetingState`].
///
/// Errors out of the decoder are *never* reported as `truncated`: an
/// unresolvable or undecodable file is a hard failure (with the legacy AAC
/// fallback — see [`read_audio_pcm`]), not a recoverable prefix.
pub struct DecodedAudio {
    /// The decoded 16 kHz mono f32 samples, pre-skip-trimmed.
    pub pcm: Vec<f32>,
    /// `true` when only a prefix of the recording could be recovered.
    pub truncated: bool,
}

/// The sidecar marker [`read_audio_pcm`] persists when a decode recovered
/// only a prefix of the recording, and [`read_meeting_state`] reads to set
/// [`MeetingState::audio_incomplete`]. An empty file; its presence is the
/// signal, not its contents.
const AUDIO_INCOMPLETE_MARKER: &str = "audio.incomplete";

/// Decode a meeting's audio file into a 16 kHz mono f32 PCM buffer.
///
/// Resolves the file via [`minutist_common::resolve_audio_path`] (0047/0048)
/// and dispatches on its extension rather than a hardcoded name or a
/// self-reported codec label: `.opus` decodes via the Ogg/Opus path below,
/// `.m4a` via [`decode_aac_m4a`]. The desktop's own recordings are always
/// `.opus` and their decode is pause-INCLUDING (the encoder pads every pause
/// gap with silence, so the buffer's duration equals wall-clock recording
/// duration — Phase 6 diarization and Phase 4 re-transcribe depend on this).
/// A synced phone `.m4a` recording carries no such guarantee: the phone's
/// recorder may simply stop encoding across a pause rather than padding it,
/// so an `.m4a` meeting's decoded duration may be shorter than wall-clock.
/// That is a known limitation, not a bug in this function — getting phone
/// recordings transcribable at all is 0047's scope; pause-timeline parity
/// for phone recordings is a separate, unscoped follow-up if it matters in
/// practice.
///
/// **Legacy fallback (issue 0051).** A recording made before phoneapp's
/// honest-format fix stored AAC bytes under the literal name `audio.opus`
/// (the mislabelling 0047 fixes on the write side going forward) — that
/// backlog already exists on disk and synced across devices, so it needs
/// rescuing without a filename migration (which has cross-device/sync-manifest
/// implications this function has no business triggering). If the resolved
/// `.opus` file fails Ogg/Opus decode, this retries it as AAC before giving
/// up. This does not weaken extension-first dispatch as the primary signal —
/// it only engages after the primary decoder has already failed, and
/// [`decode_aac_m4a`] does its own container probe, so genuinely-corrupt
/// data fails cleanly on both attempts rather than being masked.
///
/// **Prefix preservation + the `audio.incomplete` marker (issue 0065).** A
/// stream that ended without its final EOS page, or that hit a page-level
/// (CRC) error after real audio had already decoded, is a truncated
/// recording: [`decode_opus_ogg`] keeps the decoded prefix and reports
/// [`DecodedAudio::truncated`] instead of discarding the whole file or
/// failing outright. On a truncated decode this function persists an empty
/// `audio.incomplete` sidecar in the meeting folder (atomic write) and
/// [`read_meeting_state`] surfaces it as [`MeetingState::audio_incomplete`];
/// on a verified-complete decode any such marker is removed, so a clean
/// replacement file clears a stale flag. A decode that fails entirely (both
/// Opus and the AAC fallback) never writes the marker — a hard failure is
/// not a recoverable prefix.
pub fn read_audio_pcm(meeting_dir: &Path) -> AppResult<DecodedAudio> {
    let not_found = || {
        Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no resolvable audio file in {}", meeting_dir.display()),
        ))
    };
    let path = minutist_common::resolve_audio_path(meeting_dir).ok_or_else(not_found)?;
    let data = std::fs::read(&path).map_err(Error::Io)?;
    // `Error::Io` here (not `Error::InvalidState`/`AppError::InvalidInput`) is
    // deliberate: `ipc-bridge::run_post_stop_passes` matches `InvalidInput` as
    // "recorder busy, try again later" and downgrades the failure to an info
    // log. A missing or unresolvable audio file is a real failure that must
    // stay at `AppError::Io`'s severity, matching what a literal missing
    // `audio.opus` produced before this function resolved the path itself.
    let decoded = match path.extension().and_then(|e| e.to_str()) {
        Some("opus") => match decode_opus_ogg(&data) {
            Ok(decoded) => decoded,
            // Legacy fallback (issue 0051): recordings made before phoneapp's
            // honest-format fix stored AAC bytes under the literal name
            // `audio.opus` (the bug 0047 exists to fix, on the write side).
            // Extension-first dispatch is still correct going forward — this
            // is a one-way "did the primary decoder actually fail" recovery,
            // not a case of trusting a self-reported label over the
            // extension. `decode_aac_m4a` does its own container probe, so
            // it fails cleanly (a distinct error) on data that is genuinely
            // not MP4 either — this never masks a real corrupt-Opus file as
            // success.
            Err(opus_err) => match decode_aac_m4a(data) {
                Ok(pcm) => {
                    tracing::warn!(
                        target: "persistence",
                        path = %path.display(),
                        opus_error = %opus_err,
                        "audio.opus failed Ogg/Opus decode but succeeded as AAC — a pre-0047 mislabelled phone recording (issue 0051); its pause-timeline parity with wall-clock is not guaranteed (issue 0050)"
                    );
                    // The AAC path has no EOS/prefix notion: a clean decode
                    // of a mislabelled legacy file is complete.
                    DecodedAudio {
                        pcm,
                        truncated: false,
                    }
                }
                Err(aac_err) => {
                    return Err(Error::AudioDecode(format!(
                        "opus decode failed ({opus_err}); AAC fallback also failed ({aac_err})"
                    ))
                    .into())
                }
            },
        },
        Some("m4a") => {
            // A phone-recorded meeting's decoded duration has no guaranteed
            // relationship to wall-clock (see this fn's doc comment) — flag it
            // so a diarization/re-listen/voiceprint quality report for a
            // phone meeting can be traced back to this, not treated as
            // unexplained.
            tracing::warn!(
                target: "persistence",
                path = %path.display(),
                "decoding a phone-recorded .m4a meeting — pause-timeline parity with wall-clock is not guaranteed (0047 follow-up: issue 0050)"
            );
            DecodedAudio {
                pcm: decode_aac_m4a(data).map_err(Error::AudioDecode)?,
                truncated: false,
            }
        }
        _ => {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported audio file extension: {}", path.display()),
            ))
            .into())
        }
    };

    // Local audio can differ between peers. Do not sync the marker.
    let marker = meeting_dir.join(AUDIO_INCOMPLETE_MARKER);
    if decoded.truncated {
        minutist_common::fs::write_atomic(&marker, b"")?;
    } else if marker.exists() {
        if let Err(e) = std::fs::remove_file(&marker) {
            tracing::warn!(
                target: "persistence",
                path = %marker.display(),
                error = %e,
                "verified-complete audio decode but could not remove the stale audio.incomplete marker"
            );
        }
    }

    Ok(decoded)
}

/// Assemble the full restorable [`MeetingState`] for a meeting: metadata +
/// transcript + optional notes.
///
/// Notes are loaded via [`NotesStore::load`] (taking `root` + `meeting_id`)
/// and mapped to the wire-facing [`NotesDocument`] — `notes_json` is the
/// opaque Tiptap document re-serialised to a string, `notes_markdown` the
/// `notes.md` body. A meeting with no saved notes yields `notes: None`.
///
/// **Lazy notes-CRDT seed (D-O2.7).** Opening a meeting is also the migration
/// trigger: when `notes.ydoc` is absent but `notes.json` exists, this seeds
/// `notes.ydoc` from the JSON and flips `MeetingMeta::notes_format` to `1`
/// (rewriting `metadata.json`). It is idempotent (a no-op once seeded),
/// build-invariant, and per-meeting — a never-opened meeting is never touched.
/// After seeding, `notes.ydoc` is authoritative and the returned notes are
/// derived from it.
///
/// `meeting_dir` must be `{root}/{uuid}/`; `read_meeting_state` derives the
/// `(root, meeting_id)` pair `NotesStore` expects from `meta.uuid` and the
/// folder's parent, so the same on-disk layout is honoured.
pub fn read_meeting_state(meeting_dir: &Path) -> AppResult<MeetingState> {
    let mut meta = read_metadata_inner(meeting_dir)?;
    let transcript = read_transcript_inner(meeting_dir)?;

    // `NotesStore::load` resolves `{root}/{uuid}/` itself, so recover the
    // root from the folder's parent and pass the meeting id from metadata.
    let root = meeting_dir.parent().ok_or(Error::InvalidState(
        "meeting_dir has no parent; cannot resolve notes root",
    ))?;

    // Lazy one-time migration: seed notes.ydoc from notes.json on first open,
    // then record notes_format = 1 in metadata.json. The seed is idempotent;
    // the metadata flip also self-corrects a meeting whose notes.ydoc was
    // written (e.g. by a prior save) while notes_format still read 0.
    let seeded = NotesStore::seed_ydoc_if_needed(root, meta.uuid)?;
    if (seeded || meeting_dir.join("notes.ydoc").exists()) && meta.notes_format == 0 {
        // Route the flip through the guarded primitive so it takes the
        // per-meeting metadata lock (issue 0025). This is a full-struct RMW, and
        // it fires on exactly the synced meetings that receive `Claimed` /
        // `Processed` over the lifecycle stream — so an unguarded write here
        // would read `processing` before a concurrent lifecycle write and then
        // revert it. `update_metadata` re-reads under the lock, so the returned
        // `meta` reflects any such concurrent write rather than clobbering it.
        meta = crate::meeting_ops::update_metadata(root, meta.uuid, |m| {
            m.notes_format = 1;
            m.clone()
        })?;
    }

    let notes = NotesStore::load(root, meta.uuid)?.map(|data| {
        let notes_json = serde_json::to_string(&data.json).unwrap_or_else(|_| "{}".to_string());
        NotesDocument {
            notes_json,
            notes_markdown: data.markdown,
        }
    });

    Ok(MeetingState {
        meta,
        audio_incomplete: meeting_dir.join(AUDIO_INCOMPLETE_MARKER).is_file(),
        transcript,
        notes,
    })
}

/// Load a meeting's note paragraphs as [`NoteBlock`]s (#70), or an empty vec
/// when the meeting has no notes.
///
/// Reads `notes.json` via [`NotesStore`] and projects it with
/// [`note_blocks_from_json`] — anchored paragraphs carry their `data-anchor-ms`
/// recording-clock timestamp, the rest carry `None`. Mirrors
/// [`read_meeting_state`]'s root derivation: the meeting folder's parent is the
/// notes root and the uuid comes from metadata. Reads the parsed value directly
/// (no markdown round-trip), so the summariser path does not re-parse the
/// re-serialised `notes_json` string.
pub fn read_note_blocks(meeting_dir: &Path) -> AppResult<Vec<NoteBlock>> {
    let meta = read_metadata_inner(meeting_dir)?;
    let root = meeting_dir.parent().ok_or(Error::InvalidState(
        "meeting_dir has no parent; cannot resolve notes root",
    ))?;
    let blocks = NotesStore::load(root, meta.uuid)?
        .map(|data| note_blocks_from_json(&data.json))
        .unwrap_or_default();
    Ok(blocks)
}

/// Decode an Ogg/Opus byte buffer into its PCM plus a completeness verdict.
///
/// Header packets (`OpusHead`, `OpusTags`) are identified by their RFC 7845
/// magic-byte prefixes and skipped regardless of position in the stream. This
/// handles single streams, double-header sets, and chained logical bitstreams
/// without passing a header packet to the audio decoder (which would return
/// `OPUS_INVALID_PACKET`).
///
/// # Pre-skip trimming
///
/// The encoder declares a `pre_skip` count in the `OpusHead` packet (RFC 7845
/// §5.1) — the number of leading decoded samples that are codec lookahead /
/// priming, not recorded audio. The Opus decoder emits these priming samples at
/// the head of the stream, so decoded sample 0 is **not** recorded sample 0
/// unless the pre-skip is trimmed. We read the actual `pre_skip` field from the
/// `OpusHead` packet (rather than assuming the encoder's nominal value) and drop
/// exactly that many leading decoded samples, so the returned buffer's sample 0
/// aligns with recorded sample 0. Without this trim every decoded buffer is
/// pre-skip-many samples offset and over-long, biasing the diarizer overlay and
/// the offline re-transcribe timeline.
///
/// # Truncation verdict (issue 0065)
///
/// A recording killed mid-write (crash, force-quit) never gets its final
/// EOS-flagged page, and a bit-flipped page trips the `ogg` crate's CRC
/// check — both surface as a read error mid-stream. When real audio has
/// already decoded, either is treated as an abrupt-but-recoverable end of
/// stream: the decoded prefix is preserved and [`DecodedAudio::truncated`]
/// is set (ffmpeg's demuxer tolerates exactly this). Before any audio has
/// decoded, both stay fatal — that is a genuinely unreadable file, not a
/// recoverable prefix, and keeping the pre-audio tolerance would mask a
/// mislabelled AAC-under-`.opus` file (issue 0051) as a zero-length
/// "successful" Opus decode, cutting off [`read_audio_pcm`]'s AAC fallback.
fn decode_opus_ogg(data: &[u8]) -> Result<DecodedAudio, String> {
    let cursor = std::io::Cursor::new(data);
    let mut reader = PacketReader::new(cursor);

    let mut decoder = Decoder::new(SampleRate::Hz16000, Channels::Mono)
        .map_err(|e| format!("decoder init: {e}"))?;

    let mut pcm = Vec::<f32>::new();
    let mut frame_buf = vec![0.0f32; MAX_FRAME_SAMPLES];
    let mut decoded_any_packet = false;
    // The last packet that reported itself as the final packet of its logical
    // bitstream. A stream whose final page carries the EOS flag ends cleanly
    // here; a stream that stops mid-write (no EOS page) or trips a page-level
    // error after this point is truncated.
    let mut saw_eos = false;
    let mut truncated = false;

    // Pre-skip samples (16 kHz) still to be trimmed off the head of the audio.
    let mut pre_skip_remaining: u64 = 0;

    loop {
        let pkt = match reader.read_packet() {
            Ok(Some(p)) => {
                saw_eos = p.last_in_stream();
                p
            }
            Ok(None) => break,
            // A recording killed mid-write (crash, force-quit) never gets its
            // final EOS-flagged page, which trips the `ogg` crate's own I/O
            // error here even though everything up to this point decoded fine;
            // the same applies to a CRC/page-level damage error surfacing
            // after real audio. Once real audio has already decoded, keep the
            // prefix and record the truncation verdict (issue 0065). Before
            // any audio has decoded this is a genuinely unreadable file and
            // stays fatal.
            Err(e) if decoded_any_packet => {
                truncated = true;
                tracing::warn!(
                    target: "persistence",
                    error = %e,
                    "ogg stream ended without a final EOS page or hit a page error after real audio (recording likely crashed mid-write or the file is damaged); keeping the audio decoded so far and marking the meeting audio incomplete"
                );
                break;
            }
            // Also keeps a mislabelled AAC-under-`.opus` file (issue 0051)
            // failing at packet 0, so `read_audio_pcm`'s AAC fallback stays
            // reachable — a broader tolerance here would mask that case as a
            // zero-length "successful" Opus decode instead.
            Err(e) => return Err(format!("ogg read error: {e}")),
        };

        // Identify header packets by magic-byte prefix (RFC 7845 §5.1 /§5.2).
        // Skipping by count (formerly "skip first 2 packets") is fragile for
        // chained streams and double-header sets; magic-byte identification is
        // correct for any conformant Ogg/Opus stream.
        if pkt.data.starts_with(b"OpusHead") {
            pre_skip_remaining = parse_opus_head_pre_skip(&pkt.data);
            continue;
        }
        if pkt.data.starts_with(b"OpusTags") {
            continue;
        }

        let input =
            audiopus::packet::Packet::try_from(pkt.data.as_slice()).map_err(|e| e.to_string())?;
        let output =
            audiopus::MutSignals::try_from(frame_buf.as_mut_slice()).map_err(|e| e.to_string())?;

        let decoded = decoder
            .decode_float(Some(input), output, false)
            .map_err(|e| format!("decode error: {e}"))?;
        decoded_any_packet = true;

        let mut frame = &frame_buf[..decoded];
        if pre_skip_remaining > 0 {
            let trim = (pre_skip_remaining as usize).min(frame.len());
            pre_skip_remaining -= trim as u64;
            frame = &frame[trim..];
        }
        pcm.extend_from_slice(frame);
    }

    if !decoded_any_packet {
        return Err("no Opus audio packets".into());
    }
    truncated |= !saw_eos;

    Ok(DecodedAudio { pcm, truncated })
}

/// Parse the `pre_skip` field from an `OpusHead` packet and convert it from the
/// Opus internal 48 kHz rate to the decoder's 16 kHz output rate.
///
/// RFC 7845 §5.1 layout: 8-byte magic `"OpusHead"`, 1-byte version, 1-byte
/// channel count, then a little-endian `u16` `pre_skip` at byte offset 10. A
/// malformed/short packet yields a `0` pre-skip (no trim) rather than failing
/// the decode — `audio.opus` is the source of truth and a header we cannot
/// parse should degrade to the prior behaviour, not error.
fn parse_opus_head_pre_skip(head: &[u8]) -> u64 {
    if head.len() < 12 || &head[..8] != b"OpusHead" {
        return 0;
    }
    let pre_skip_48k = u16::from_le_bytes([head[10], head[11]]) as u64;
    // The OpusHead pre_skip is always at the 48 kHz internal sample rate
    // regardless of the decode rate (RFC 7845 §5.1). The decoder here outputs
    // 16 kHz, so scale down by 48000/16000 = 3.
    pre_skip_48k * SAMPLE_RATE_OUT_HZ / OPUS_INTERNAL_RATE_HZ
}

/// Input block size fed to rubato's FFT resampler in one call, matching
/// `audio-capture::resample`'s tested value. This is an independent one-shot
/// (not streaming) use — the two crates decode from different starting
/// points (a live device stream vs. a whole file already in memory) — so the
/// resample glue is duplicated here rather than sharing an instance.
const RESAMPLE_CHUNK_IN: usize = 1024;

/// A native sample rate outside this range cannot be a real recording (typical
/// audio is 8 kHz–192 kHz); reject it before it reaches rubato, whose
/// `FftFixedIn` sizes an internal FFT buffer from the input/output rate ratio
/// — an untrusted, corrupted, or bit-flipped rate field could otherwise
/// demand a multi-gigabyte allocation and abort the process instead of
/// failing the decode.
const MAX_PLAUSIBLE_SAMPLE_RATE_HZ: u32 = 192_000;
const MIN_PLAUSIBLE_SAMPLE_RATE_HZ: u32 = 1_000;

/// Iterate the ISO-BMFF boxes laid end to end in `data` as `(fourcc, body)`,
/// stopping at the first header whose size does not fit.
fn mp4_boxes(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(data.get(..4)?.try_into().ok()?);
        let kind: [u8; 4] = data.get(4..8)?.try_into().ok()?;
        let (header, size) = match size {
            0 => (8, data.len()),
            1 => {
                let large = u64::from_be_bytes(data.get(8..16)?.try_into().ok()?);
                (16, usize::try_from(large).ok()?)
            }
            n => (8, n as usize),
        };
        let body = data.get(header..size)?;
        data = &data[size..];
        Some((kind, body))
    })
}

/// Body of the first box reached by following `path` down from `data`.
fn mp4_find<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    path.iter().try_fold(data, |data, want| {
        mp4_boxes(data)
            .find(|(kind, _)| kind == *want)
            .map(|(_, body)| body)
    })
}

fn be_u32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

/// Encoder priming (the AAC counterpart of Opus's `pre_skip`) as recorded in
/// an `.m4a` container.
#[derive(Default)]
struct Priming {
    count: u64,
    /// Units per second of `count`; `None` when it counts source samples.
    timescale: Option<u32>,
}

impl Priming {
    fn samples_at(&self, native_rate: u32) -> usize {
        let timescale = u64::from(self.timescale.unwrap_or(native_rate).max(1));
        usize::try_from(self.count.saturating_mul(u64::from(native_rate)) / timescale)
            .unwrap_or(usize::MAX)
    }
}

/// Read the priming from the audio track's edit list, else from `iTunSMPB`.
/// A file carrying neither yields zero.
fn parse_aac_priming(data: &[u8]) -> Priming {
    let Some(moov) = mp4_find(data, &[b"moov"]) else {
        return Priming::default();
    };
    elst_priming(moov)
        .filter(|priming| priming.count > 0)
        .or_else(|| itunsmpb_priming(moov))
        .unwrap_or_default()
}

/// `media_time` of the audio track's first non-empty `elst` entry, in the
/// track's `mdhd` timescale.
fn elst_priming(moov: &[u8]) -> Option<Priming> {
    let trak = mp4_boxes(moov)
        .filter(|(kind, _)| kind == b"trak")
        .map(|(_, body)| body)
        .find(|trak| {
            mp4_find(trak, &[b"mdia", b"hdlr"]).and_then(|hdlr| hdlr.get(8..12))
                == Some(&b"soun"[..])
        })?;
    let mdhd = mp4_find(trak, &[b"mdia", b"mdhd"])?;
    let timescale = be_u32(mdhd, if *mdhd.first()? == 1 { 20 } else { 12 })?;

    let elst = mp4_find(trak, &[b"edts", b"elst"])?;
    let version = *elst.first()?;
    // Entry: segment_duration, media_time (both u32 or both u64), media_rate.
    let entry_len = if version == 1 { 20 } else { 12 };
    let media_time = elst
        .get(8..)?
        .chunks_exact(entry_len)
        .take(be_u32(elst, 4)? as usize)
        .find_map(|entry| {
            let media_time = if version == 1 {
                i64::from_be_bytes(entry[8..16].try_into().ok()?)
            } else {
                i64::from(i32::from_be_bytes(entry[4..8].try_into().ok()?))
            };
            // -1 marks an empty edit, which skips no media.
            u64::try_from(media_time).ok()
        })?;
    Some(Priming {
        count: media_time,
        timescale: Some(timescale),
    })
}

/// Encoder delay from the `iTunSMPB` freeform metadata item: space-separated
/// hex fields (reserved, delay, padding, length, ...) counted in samples at
/// the source rate.
fn itunsmpb_priming(moov: &[u8]) -> Option<Priming> {
    // `meta` is a FullBox: version and flags precede its children.
    let meta = mp4_find(moov, &[b"udta", b"meta"])?.get(4..)?;
    let item = mp4_boxes(mp4_find(meta, &[b"ilst"])?)
        .filter(|(kind, _)| kind == b"----")
        .map(|(_, body)| body)
        .find(|item| {
            mp4_find(item, &[b"name"]).and_then(|name| name.get(4..)) == Some(&b"iTunSMPB"[..])
        })?;
    // `data` carries a 4-byte type and a 4-byte locale before the value.
    let value = std::str::from_utf8(mp4_find(item, &[b"data"])?.get(8..)?).ok()?;
    let count = u64::from_str_radix(value.split_whitespace().nth(1)?, 16).ok()?;
    Some(Priming {
        count,
        timescale: None,
    })
}

/// Decode an AAC-in-MP4 (`.m4a`) byte buffer into a 16 kHz mono f32 PCM
/// vector: [`decode_aac_m4a_native`], then resample from the track's native
/// rate to 16 kHz if it differs.
///
/// Unlike [`decode_opus_ogg`], there is no pause-padding contract here; see
/// [`read_audio_pcm`]'s doc comment for what that means for a phone-recorded
/// meeting's decoded duration.
fn decode_aac_m4a(data: Vec<u8>) -> Result<Vec<f32>, String> {
    let (mono, native_rate) = decode_aac_m4a_native(data)?;
    if native_rate == SAMPLE_RATE_OUT_HZ as u32 {
        Ok(mono)
    } else {
        resample_mono_to_16k(&mono, native_rate)
    }
}

/// Probe the container, decode every packet on the first audio track and
/// downmix to mono at the track's native rate, with the encoder priming from
/// [`parse_aac_priming`] removed. symphonia's `isomp4`/`aac` pair does no
/// gapless trimming of its own.
fn decode_aac_m4a_native(data: Vec<u8>) -> Result<(Vec<f32>, u32), String> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    // Read before the demuxer takes ownership of the bytes.
    let priming = parse_aac_priming(&data);

    let cursor = std::io::Cursor::new(data);
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

    let mut hint = Hint::new();
    hint.with_extension("m4a");

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("probing container: {e}"))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| "no audio track in container".to_string())?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| "track has no audio codec parameters".to_string())?
        .clone();
    let native_rate = audio_params
        .sample_rate
        .ok_or_else(|| "track has no sample rate".to_string())?;
    if !(MIN_PLAUSIBLE_SAMPLE_RATE_HZ..=MAX_PLAUSIBLE_SAMPLE_RATE_HZ).contains(&native_rate) {
        return Err(format!(
            "implausible sample rate {native_rate} Hz (expected {MIN_PLAUSIBLE_SAMPLE_RATE_HZ}-{MAX_PLAUSIBLE_SAMPLE_RATE_HZ})"
        ));
    }

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|e| format!("decoder init: {e}"))?;

    let mut mono = Vec::<f32>::new();
    let mut interleaved = Vec::<f32>::new();
    let mut packets_seen = 0u32;
    let mut packets_failed = 0u32;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(e) => return Err(format!("reading packet: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        packets_seen += 1;
        let audio_buf = match decoder.decode(&packet) {
            Ok(buf) => buf,
            // A single malformed packet does not invalidate the whole file —
            // skip it and keep decoding, mirroring symphonia's own examples —
            // but count it: if EVERY packet fails this way, that's a corrupt
            // file, not a legitimately silent/empty one (below).
            Err(SymphoniaError::DecodeError(_)) => {
                packets_failed += 1;
                continue;
            }
            Err(e) => return Err(format!("decoding packet: {e}")),
        };
        let channels = audio_buf.spec().channels().count();
        let n = audio_buf.samples_interleaved();
        if channels == 0 || n == 0 {
            packets_failed += 1;
            continue;
        }
        interleaved.resize(n, 0.0f32);
        audio_buf.copy_to_slice_interleaved(&mut interleaved);
        for frame in interleaved.chunks(channels) {
            mono.push(frame.iter().sum::<f32>() / channels as f32);
        }
    }
    if packets_seen > 0 && packets_failed == packets_seen {
        return Err(format!(
            "every packet on the audio track failed to decode ({packets_failed}/{packets_seen}) — container probed but the encoded audio is corrupt"
        ));
    }
    if packets_failed > 0 {
        tracing::warn!(
            target: "persistence",
            packets_failed,
            packets_seen,
            "some AAC packets failed to decode and were skipped"
        );
    }

    mono.drain(..mono.len().min(priming.samples_at(native_rate)));
    Ok((mono, native_rate))
}

/// Resample a whole mono f32 buffer from `native_rate` to 16 kHz via rubato's
/// `FftFixedIn`, processing in fixed-size chunks (the resampler requires a
/// consistent input block size). The final partial chunk is zero-padded to
/// feed the resampler, then the corresponding tail of the OUTPUT — the
/// portion attributable to that padding, computed from the same rate ratio —
/// is trimmed, so the padding never surfaces as fabricated trailing silence
/// or FFT edge-effect ringing in the returned buffer.
fn resample_mono_to_16k(input: &[f32], native_rate: u32) -> Result<Vec<f32>, String> {
    use rubato::{FftFixedIn, Resampler};

    let mut resampler = FftFixedIn::<f32>::new(
        native_rate as usize,
        SAMPLE_RATE_OUT_HZ as usize,
        RESAMPLE_CHUNK_IN,
        1,
        1,
    )
    .map_err(|e| format!("resampler init: {e}"))?;

    let mut out = Vec::with_capacity(
        (input.len() as u64 * SAMPLE_RATE_OUT_HZ / native_rate.max(1) as u64) as usize,
    );
    for chunk in input.chunks(RESAMPLE_CHUNK_IN) {
        let block = if chunk.len() == RESAMPLE_CHUNK_IN {
            chunk.to_vec()
        } else {
            // Final partial chunk: zero-pad to the resampler's fixed input
            // size; the padded portion's corresponding output tail is
            // trimmed below.
            let mut padded = chunk.to_vec();
            padded.resize(RESAMPLE_CHUNK_IN, 0.0);
            padded
        };
        let result = resampler
            .process(&[&block[..]], None)
            .map_err(|e| format!("resampling: {e}"))?;
        out.extend_from_slice(&result[0]);
    }

    // Exact expected output length for `input.len()` real samples at this
    // rate ratio; anything beyond it in `out` is an artefact of the last
    // chunk's zero-padding.
    let expected_len = (input.len() as u64 * SAMPLE_RATE_OUT_HZ as u64)
        .div_ceil(native_rate.max(1) as u64) as usize;
    out.truncate(expected_len.min(out.len()));
    Ok(out)
}

#[cfg(test)]
pub(crate) fn decode_opus_ogg_for_test(data: &[u8]) -> Result<DecodedAudio, String> {
    decode_opus_ogg(data)
}

#[cfg(test)]
pub(crate) fn decode_aac_m4a_for_test(data: &[u8]) -> Result<Vec<f32>, String> {
    decode_aac_m4a(data.to_vec())
}

#[cfg(test)]
pub(crate) fn decode_aac_m4a_native_for_test(data: &[u8]) -> Result<(Vec<f32>, u32), String> {
    decode_aac_m4a_native(data.to_vec())
}

#[cfg(test)]
pub(crate) fn aac_priming_samples_for_test(data: &[u8], native_rate: u32) -> usize {
    parse_aac_priming(data).samples_at(native_rate)
}

#[cfg(test)]
pub(crate) fn parse_opus_head_pre_skip_for_test(head: &[u8]) -> u64 {
    parse_opus_head_pre_skip(head)
}
