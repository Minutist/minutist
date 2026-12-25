//! The pause-excluding clock: maps between the pause-INCLUDING decoded PCM and the pause-EXCLUDING clock the live transcript, re-transcribe, and re-listen paths share.

use minutist_common::AudioPause;

use super::*;

/// A contiguous non-pause region of the decoded PCM, tagged with where it sits
/// on the pause-EXCLUDING clock (TIMELINE-DRIFT #4). `src_start..src_end` index
/// the original (pause-INCLUDING) `pcm`; `excl_start_ms` is the region's start
/// on the pause-excluding timeline (the cumulative duration of all kept audio
/// before it).
pub(crate) struct KeptRegion {
    pub(super) src_start: usize,
    pub(super) src_end: usize,
    pub(super) excl_start_ms: u64,
}

/// Amplitude at or below which a sample counts as "silent" for pause detection.
/// The Opus encoder synthesises exact-zero frames for a pause; the lossy decode
/// reconstructs them as very-low-amplitude samples (the existing persistence
/// pause tests assert the pause region decodes to `< 0.02` peak), so a small
/// epsilon reliably catches encoder pause padding without flagging speech.
const PAUSE_SILENCE_EPS: f32 = 0.02;

/// Minimum length of a near-silent run to be inferred as a recording **pause**
/// (and excluded from the pause-excluding timeline). Set comfortably above the
/// live accumulator's `MAX_GAP_MS` (3 s) inter-utterance cap, so that few natural
/// quiet gaps, which the live capture clock counts, are mistaken for one.
const PAUSE_MIN_MS: u64 = 4000;

/// Decode a meeting's audio and locate its non-pause regions.
pub(crate) fn read_audio_regions(
    meeting_dir: &std::path::Path,
) -> AppResult<(persistence::DecodedAudio, Vec<KeptRegion>)> {
    let pauses = persistence::read_metadata(meeting_dir)?.pauses;
    let audio = persistence::read_audio_pcm(meeting_dir)?;
    let regions = match pauses {
        Some(pauses) => regions_between(audio.pcm.len(), &pauses),
        None => pause_excluding_segments(&audio.pcm),
    };
    Ok((audio, regions))
}

/// The regions of `len` samples of audio outside the saved `pauses`. The audio
/// can be shorter than the recording when only a prefix of it decodes.
pub(crate) fn regions_between(len: usize, pauses: &[AudioPause]) -> Vec<KeptRegion> {
    let mut regions = Vec::with_capacity(pauses.len() + 1);
    let mut kept_samples = 0;
    let mut src_start = 0;
    let bounds = pauses
        .iter()
        .map(|p| (p.start_sample as usize, p.end_sample as usize))
        .chain([(len, len)]);
    for (pause_start, pause_end) in bounds {
        let src_end = pause_start.min(len);
        if src_end > src_start {
            regions.push(KeptRegion {
                src_start,
                src_end,
                excl_start_ms: kept_samples as u64 * 1000 / SAMPLE_RATE_HZ,
            });
            kept_samples += src_end - src_start;
        }
        src_start = src_start.max(pause_end);
    }
    regions
}

/// Infer the non-pause regions of a recording whose pauses were not saved.
///
/// A "pause" is a run of at least `PAUSE_MIN_MS` of near-silent
/// (`|x| <= PAUSE_SILENCE_EPS`) samples. Each returned [`KeptRegion`] carries
/// the source index range of kept audio plus its start offset on the
/// pause-EXCLUDING clock, which advances only over kept audio. Short quiet gaps
/// (below the threshold) are NOT split out — they remain part of a kept region,
/// matching the live capture clock which counts them. A longer natural quiet gap
/// is mistaken for a pause, which moves later audio earlier on that clock.
pub(crate) fn pause_excluding_segments(pcm: &[f32]) -> Vec<KeptRegion> {
    let pause_min_samples = (PAUSE_MIN_MS as usize * SAMPLE_RATE_HZ as usize) / 1000;

    let mut regions: Vec<KeptRegion> = Vec::new();
    let mut excl_start_ms: u64 = 0;
    let mut region_start = 0usize; // start of the current kept region
    let mut i = 0usize;

    while i < pcm.len() {
        // Measure a near-silent run starting at `i`.
        if pcm[i].abs() <= PAUSE_SILENCE_EPS {
            let run_start = i;
            let mut j = i;
            while j < pcm.len() && pcm[j].abs() <= PAUSE_SILENCE_EPS {
                j += 1;
            }
            let run_len = j - run_start;

            if run_len >= pause_min_samples {
                // This silent run is a pause. Close the current kept region at
                // `run_start` (it ends just before the pause) and skip the run.
                if run_start > region_start {
                    let kept_len = run_start - region_start;
                    regions.push(KeptRegion {
                        src_start: region_start,
                        src_end: run_start,
                        excl_start_ms,
                    });
                    excl_start_ms += (kept_len as u64 * 1000) / SAMPLE_RATE_HZ;
                }
                // The next kept region begins after the pause; its
                // pause-excluding start is unchanged (the pause contributed no
                // pause-excluding time), exactly as the live capture clock froze
                // during the pause.
                region_start = j;
            }
            // Else: a short quiet gap — keep it in the current region.
            i = j;
        } else {
            i += 1;
        }
    }

    // Close the trailing kept region.
    if pcm.len() > region_start {
        regions.push(KeptRegion {
            src_start: region_start,
            src_end: pcm.len(),
            excl_start_ms,
        });
    }

    regions
}

/// Keep only `regions` of `pcm`, in place, so that every region starts at its
/// `excl_start_ms`. That rounds down, so a region may overwrite the last
/// fraction of a millisecond of the one before.
pub(crate) fn remove_pauses(pcm: &mut Vec<f32>, regions: &[KeptRegion]) {
    let mut kept = 0;
    for region in regions {
        let start = (region.excl_start_ms * SAMPLE_RATE_HZ / 1000) as usize;
        pcm.copy_within(region.src_start..region.src_end, start);
        kept = start + region.src_end - region.src_start;
    }
    pcm.truncate(kept);
}

/// Map a pause-EXCLUDING window `[start_ms, end_ms)` (transcript-clock
/// timestamps) onto a single slice of the pause-INCLUDING decoded PCM that
/// `regions` describes.
///
/// **Straddling a pause (W1 decision — clamp, do NOT concatenate).** A
/// pause-excluding window can span a skipped pause, which on the
/// pause-INCLUDING clock maps to two disjoint PCM ranges separated by the
/// pause's synthesised silence. Concatenating them would seam two non-adjacent
/// audio spans and make the re-transcribed timestamps impossible to map cleanly
/// back onto the meeting timeline. v1 therefore **clamps to the single kept
/// region that contains `start_ms`** and slices within it up to `end_ms` (or the
/// region end, whichever is first). The tool's `description` states this caveat.
/// Returns `None` when `start_ms` falls past the last kept region's
/// excluding-clock extent (an out-of-range request).
pub(crate) fn excluding_range_to_pcm_slice(
    regions: &[KeptRegion],
    start_ms: u64,
    end_ms: u64,
) -> Option<std::ops::Range<usize>> {
    for region in regions {
        let region_kept_samples = region.src_end - region.src_start;
        let region_excl_len_ms =
            (region_kept_samples as u64 * 1000) / SAMPLE_RATE_HZ;
        let region_excl_end_ms = region.excl_start_ms + region_excl_len_ms;

        // The first region whose excluding-clock extent contains `start_ms`.
        if start_ms < region_excl_end_ms {
            // Offset of `start_ms` within this region, in pause-excluding ms.
            let into_region_ms = start_ms.saturating_sub(region.excl_start_ms);
            let start_off = (into_region_ms as usize * SAMPLE_RATE_HZ as usize) / 1000;
            // Clamp `end_ms` to this region (W1 clamp decision).
            let clamped_end_ms = end_ms.min(region_excl_end_ms);
            let end_into_region_ms = clamped_end_ms.saturating_sub(region.excl_start_ms);
            let end_off = (end_into_region_ms as usize * SAMPLE_RATE_HZ as usize) / 1000;

            let lo = region.src_start + start_off.min(region_kept_samples);
            let hi = region.src_start + end_off.min(region_kept_samples);
            if hi <= lo {
                return None;
            }
            return Some(lo..hi);
        }
    }
    None
}

/// Encode a 16 kHz mono f32 PCM slice as a self-contained little-endian PCM16
/// WAV byte buffer (44-byte RIFF/WAVE header + samples). Backs
/// [`crate::Orchestrator::extract_segment_wav`], which hands the webview a
/// pre-cut, seek-free clip for the transcript "play segment" affordance:
/// serving WAV (not the source Ogg/Opus) keeps the granule-position
/// non-conformance (#0024) and all container quirks out of the playback path.
pub(crate) fn pcm16_wav(samples: &[f32]) -> Vec<u8> {
    // The caller (`extract_segment_wav`) caps the slice well under 4 GiB; assert
    // it so the u32 RIFF / `data` length fields below cannot silently truncate.
    debug_assert!(
        samples
            .len()
            .checked_mul(2)
            .is_some_and(|n| n <= u32::MAX as usize),
        "pcm16_wav slice too large for a 32-bit WAV length field",
    );
    let sr = SAMPLE_RATE_HZ as u32;
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt-chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // audio format = PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // channels = mono
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes()); // byte rate (mono, 16-bit)
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}
