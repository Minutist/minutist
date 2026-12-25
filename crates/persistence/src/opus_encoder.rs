//! Opus/Ogg encoder for `audio.opus` files.
//!
//! Writes a compliant Opus-in-Ogg bitstream (RFC 7845) to any `std::io::Write`
//! target. Sample rate: 16 kHz mono f32. Bitrate: 32 kbps. Frame size: 20 ms
//! (320 samples).
//!
//! # Pause/resume gap mechanics — option (b), zero-sample padding
//!
//! A single Ogg logical bitstream is used throughout the recording. On pause,
//! the encoder records the wall-clock instant and flushes any pending partial
//! frame. On resume, the elapsed pause duration is converted to the nearest
//! multiple of `FRAME_SAMPLES` (20 ms / 320 samples at 16 kHz) and that many
//! zero-sample (silent) Opus frames are written to the stream. The resulting
//! `audio.opus` contains genuine silent audio for the paused interval, making
//! the decoded duration equal to (recorded_audio + pause_duration) within ±20 ms
//! (one frame).
//!
//! # Why not option (a) — granule jump
//!
//! The `ogg` crate's `PacketWriter::write_packet` accepts an `absgp` that sets
//! the Ogg page's granule position. Jumping the granule forward does encode the
//! gap in the container's timeline metadata, but the Opus decoder itself counts
//! *packets*, not granule positions — it decodes exactly the packets present in
//! the stream and does not interpolate silence for missing packets. Testing
//! confirmed that a granule-only jump produces the same decoded sample count as
//! a stream without the jump: the decoder sees no packets to decode for the gap
//! interval and therefore produces no silence. Option (b) is the correct choice
//! for accurate decoded duration.
//!
//! # Kill safety (issue 0024)
//!
//! `PacketWriter` holds packets in an open Ogg page, and the production target
//! is a `BufWriter<File>`, so encoded audio can sit in user-space buffers when
//! a force-kill lands — the file then ends mid-page with no EOS. Every
//! [`PAGE_FLUSH_GRANULE`] granule units (1 s of audio) the encoder closes the
//! page with `EndPage` and flushes the writer through to the OS; `finalise`
//! flushes after the EOS packet as well. A killed recording therefore keeps a
//! decodable prefix up to the last flush.

use std::io::Write;
use std::time::Instant;

use audiopus::coder::Encoder as OpusEncoder;
use audiopus::{Application, Bitrate, Channels, SampleRate};
use minutist_common::AudioPause;
use ogg::{PacketWriteEndInfo, PacketWriter};

use crate::error::{Error, Result};

/// Samples per Opus frame at 16 kHz — 20 ms.
pub const FRAME_SAMPLES: usize = 320;
/// Sample rate mandated by the architecture (16 kHz mono).
pub const SAMPLE_RATE: u32 = 16_000;
/// Granule-position increment per 20 ms frame, in the Opus container's mandated
/// **48 kHz** units (RFC 7845 §4 — Ogg/Opus granule positions are always at
/// 48 kHz regardless of the decode rate). 320 samples @16 kHz = 960 @48 kHz.
///
/// Writing the raw 16 kHz frame count here was the #0024 non-conformance: every
/// conformant reader (VLC, WMP, libsndfile) computes duration = granule/48000
/// and so saw 1/3 the real length, stopping playback early and rejecting the
/// file as malformed. Our own decoder counts packets/samples and ignores the
/// granule, so this only affects external interpretation.
const GRANULE_PER_FRAME: u64 = FRAME_SAMPLES as u64 * 48_000 / SAMPLE_RATE as u64;
/// Target bitrate in bps (32 kbps).
const BITRATE_BPS: i32 = 32_000;
/// Maximum encoded packet size in bytes (generous upper bound for 32 kbps).
const MAX_PACKET_BYTES: usize = 4000;
/// Granule units between forced page closes + writer flushes (#0024): 50
/// frames = 1 s of audio. Bounds what an unclean shutdown can lose.
const PAGE_FLUSH_GRANULE: u64 = 50 * GRANULE_PER_FRAME;

/// Internal state of the encoder regarding pause.
enum PauseState {
    /// Actively encoding audio.
    Recording,
    /// Paused; holds the instant the pause started.
    Paused { paused_at: Instant },
}

/// Ogg/Opus encoder that writes directly to a `Write` target.
pub struct OggOpusEncoder<W: Write> {
    encoder: OpusEncoder,
    writer: PacketWriter<'static, W>,
    /// Ogg logical bitstream serial number.
    serial: u32,
    /// Current granule position — cumulative samples at the Opus container's
    /// 48 kHz rate (RFC 7845), advancing by [`GRANULE_PER_FRAME`] per frame.
    granule: u64,
    /// Samples accumulated but not yet forming a complete frame.
    pending: Vec<f32>,
    /// Pause state.
    pause_state: PauseState,
    /// The pauses so far, including the zero-padding that completes the frame
    /// open when each one began.
    pauses: Vec<AudioPause>,
    /// Whether the Ogg/Opus headers have been written.
    headers_written: bool,
    /// Reused encode target for `OpusEncoder::encode_float`, sized once to
    /// [`MAX_PACKET_BYTES`] instead of allocating fresh on every 20 ms frame.
    /// `PacketWriter::write_packet` may retain a packet inside a
    /// partially-built Ogg page past the call that submits it, so only the
    /// encoded byte range is copied out into an owned buffer for the writer;
    /// this field itself is never handed away.
    scratch: Vec<u8>,
}

impl<W: Write> OggOpusEncoder<W> {
    /// Construct a new encoder. Headers are written lazily on the first call to
    /// `push_samples` (or `write_headers` explicitly).
    pub fn new(writer: W) -> Result<Self> {
        let mut encoder = OpusEncoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip)?;
        encoder.set_bitrate(Bitrate::BitsPerSecond(BITRATE_BPS))?;
        encoder.set_complexity(5)?;

        // Seed the serial number from the current time's subsec nanos xor'd
        // with a constant. `rand` is not a dep in this crate.
        let serial: u32 = {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0x5EED_1234);
            nanos ^ 0xDEAD_BEEF
        };

        Ok(Self {
            encoder,
            writer: PacketWriter::new(writer),
            serial,
            granule: 0,
            pending: Vec::new(),
            pause_state: PauseState::Recording,
            pauses: Vec::new(),
            headers_written: false,
            scratch: vec![0u8; MAX_PACKET_BYTES],
        })
    }

    /// Write the Ogg/Opus identification and comment headers.
    ///
    /// Must be called before any audio packets. Called automatically by
    /// `push_samples` if not called explicitly.
    pub fn write_headers(&mut self) -> Result<()> {
        if self.headers_written {
            return Ok(());
        }

        // The decoder delays the audio by the encoder lookahead. Declaring exactly
        // that much pre-skip, in 48 kHz units, puts decoded sample 0 at recorded
        // sample 0.
        let pre_skip = self.encoder.lookahead()? * 48_000 / SAMPLE_RATE;

        // --- OpusHead packet (RFC 7845 §5.1) ---
        let mut head = Vec::with_capacity(19);
        head.extend_from_slice(b"OpusHead");
        head.push(1); // version
        head.push(1); // channel count (mono)
        head.extend_from_slice(&(pre_skip as u16).to_le_bytes());
        // input sample rate (informational field; not the Opus internal rate).
        head.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        head.extend_from_slice(&0u16.to_le_bytes()); // output gain
        head.push(0); // channel mapping family (0 = mono/stereo RTP)

        self.writer
            .write_packet(
                head,
                self.serial,
                PacketWriteEndInfo::EndPage,
                /* absgp = */ 0,
            )
            .map_err(Error::Io)?;

        // --- OpusTags packet (RFC 7845 §5.2) ---
        let mut tags = Vec::new();
        tags.extend_from_slice(b"OpusTags");
        let vendor = b"minutist persistence v0";
        tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        tags.extend_from_slice(vendor);
        tags.extend_from_slice(&0u32.to_le_bytes()); // user comment list length = 0

        self.writer
            .write_packet(
                tags,
                self.serial,
                PacketWriteEndInfo::EndPage,
                /* absgp = */ 0,
            )
            .map_err(Error::Io)?;

        self.headers_written = true;
        Ok(())
    }

    /// Feed raw f32 PCM samples (16 kHz mono). Encodes full frames immediately;
    /// partial frames are buffered internally and flushed on `finalise`.
    pub fn push_samples(&mut self, samples: &[f32]) -> Result<()> {
        self.write_headers()?;

        if let PauseState::Paused { .. } = self.pause_state {
            return Err(Error::InvalidState(
                "push_samples called while paused; call resume() first",
            ));
        }

        self.pending.extend_from_slice(samples);

        while self.pending.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending.drain(..FRAME_SAMPLES).collect();
            self.encode_frame(&frame)?;
        }

        Ok(())
    }

    /// Pause encoding. Records the wall-clock time so the gap can be computed
    /// on resume. Flushes any pending partial frame as silence so the stream
    /// boundary is clean.
    pub fn pause(&mut self) -> Result<()> {
        if let PauseState::Paused { .. } = self.pause_state {
            return Err(Error::InvalidState("pause called while already paused"));
        }

        let start_sample = self.encoded_samples() + self.pending.len() as u64;

        // Flush pending partial frame, zero-padded to a full frame.
        if !self.pending.is_empty() {
            let mut padded = self.pending.drain(..).collect::<Vec<_>>();
            padded.resize(FRAME_SAMPLES, 0.0f32);
            self.encode_frame(&padded)?;
        }
        self.pauses.push(AudioPause {
            start_sample,
            end_sample: self.encoded_samples(),
        });

        self.pause_state = PauseState::Paused {
            paused_at: Instant::now(),
        };

        tracing::debug!(
            target: "persistence",
            granule = self.granule,
            "encoder paused"
        );

        Ok(())
    }

    /// Samples encoded into the stream so far.
    fn encoded_samples(&self) -> u64 {
        self.granule / GRANULE_PER_FRAME * FRAME_SAMPLES as u64
    }

    /// Resume after a pause.
    ///
    /// Encodes zero-sample (silent) Opus frames for the elapsed pause duration,
    /// producing genuine silence in the decoded output (option b — see module
    /// doc). The number of silent frames is rounded to the nearest 20 ms
    /// boundary, so the gap accuracy is ±20 ms (well within the ±50 ms budget).
    pub fn resume(&mut self) -> Result<()> {
        let paused_at = match self.pause_state {
            PauseState::Paused { paused_at } => paused_at,
            PauseState::Recording => {
                return Err(Error::InvalidState("resume called while not paused"))
            }
        };

        let elapsed = paused_at.elapsed();

        // Round pause duration to the nearest frame boundary.
        let pause_samples_f = elapsed.as_secs_f64() * SAMPLE_RATE as f64;
        let pause_frames = (pause_samples_f / FRAME_SAMPLES as f64).round() as u64;

        self.finish_resume(pause_frames, elapsed.as_millis() as u64)
    }

    /// Shared resume tail: leave the paused state and synthesise `pause_frames`
    /// zero-sample (silent) Opus frames so the decoded audio includes the pause
    /// interval (option b). This is the single code path that makes
    /// `read_audio_pcm` pause-INCLUDING; `resume()` drives it from the measured
    /// wall-clock pause, the test seam from an injected frame count.
    ///
    /// # Why no `reset_state()` (TIMELINE-DRIFT #2)
    ///
    /// This previously called `encoder.reset_state()` here to keep post-gap
    /// audio from being "contaminated by pre-pause residue". But `reset_state`
    /// re-primes the encoder: the codec lookahead delay (the `pre_skip` priming
    /// the decoder emits) is re-introduced at the head of the post-reset audio
    /// and is **never compensated** — the `OpusHead` `pre_skip` field only
    /// trims the priming at the *stream start*, once. So every pause added
    /// roughly one lookahead's worth of uncompensated decoded samples, and the
    /// decoded duration drifted further from wall-clock with each pause.
    ///
    /// Keeping the encoder state continuous across the pause avoids that: the
    /// synthesised silent run flushes the encoder's short-term memory naturally
    /// (it is genuine silence the codec encodes contiguously, with no new
    /// priming gap), so the decoded duration gains no uncompensated lookahead
    /// per pause while still carrying the full pause silence.

    /// Real silent frames encoded during a long-pause warm-up. After this many
    /// genuine silent encodes the encoder's output has converged (its internal
    /// state settles to a steady zero-input response), so the remaining frames
    /// reuse the warm-up's LAST packet bytes instead of encoding them.
    const PAUSE_WARMUP_FRAMES: u64 = 4;

    /// Synthesise the pause gap: leave the paused state and write `pause_frames`
    /// silent Opus frames so the decoded audio includes the pause interval
    /// (option b). Warm-up frames are encoded for real; beyond the warm-up the
    /// last packet's bytes are reused ([`Self::bulk_silent_run`]) so a
    /// multi-hour pause cannot stall the drain loop.
    fn finish_resume(&mut self, pause_frames: u64, pause_ms: u64) -> Result<()> {
        self.write_headers()?;
        self.pause_state = PauseState::Recording;

        let warmup = pause_frames.min(Self::PAUSE_WARMUP_FRAMES);
        let mut last_packet: Vec<u8> = Vec::new();
        for _ in 0..warmup {
            last_packet = self.encode_silent_frame()?;
            self.write_silent_packet(&last_packet)?;
        }

        if pause_frames > warmup {
            // Bulk synthesis: reuse the last warm-up packet for the remaining
            // frames (identical bytes, identical granule progression), keeping
            // the EndPage flush cadence but issuing ONE writer flush after the
            // bulk write instead of one per flush boundary.
            self.bulk_silent_run(pause_frames - warmup, &last_packet)?;
        } else {
            self.writer.inner_mut().flush().map_err(Error::Io)?;
        }
        let end_sample = self.encoded_samples();
        if let Some(pause) = self.pauses.last_mut() {
            pause.end_sample = end_sample;
        }

        tracing::debug!(
            target: "persistence",
            pause_ms,
            pause_frames,
            new_granule = self.granule,
            "encoder resumed; silence frames written"
        );

        Ok(())
    }

    /// Encode one genuine silent frame and return its packet bytes.
    ///
    /// The encoder's internal state stays valid across the call (no
    /// `reset_state()` — see TIMELINE-DRIFT #2), so subsequent real audio
    /// encodes normally after the pause.
    fn encode_silent_frame(&mut self) -> Result<Vec<u8>> {
        let silent = vec![0.0f32; FRAME_SAMPLES];
        let n = self.encoder.encode_float(&silent, &mut self.scratch)?;
        Ok(self.scratch[..n].to_vec())
    }

    /// Advance the granule one silent frame and write `packet`, closing the
    /// page and flushing the writer at every [`PAGE_FLUSH_GRANULE`] boundary,
    /// exactly as [`Self::encode_frame`] does for a real frame.
    fn write_silent_packet(&mut self, packet: &[u8]) -> Result<()> {
        self.granule += GRANULE_PER_FRAME;
        let periodic_flush = self.granule % PAGE_FLUSH_GRANULE == 0;
        let end_info = if periodic_flush {
            PacketWriteEndInfo::EndPage
        } else {
            PacketWriteEndInfo::NormalPacket
        };
        self.writer
            .write_packet(packet.to_vec(), self.serial, end_info, self.granule)
            .map_err(Error::Io)?;
        if periodic_flush {
            self.writer.inner_mut().flush().map_err(Error::Io)?;
        }
        Ok(())
    }

    /// Write `count` copies of `packet`, advancing the granule one
    /// [`GRANULE_PER_FRAME`] step each and closing the page at every
    /// [`PAGE_FLUSH_GRANULE`] boundary (the same EndPage cadence as
    /// [`Self::encode_frame`]), then flushing the writer ONCE after the bulk
    /// write — no per-boundary flush syscall during a long pause.
    fn bulk_silent_run(&mut self, count: u64, packet: &[u8]) -> Result<()> {
        for _ in 0..count {
            self.granule += GRANULE_PER_FRAME;
            let periodic_flush = self.granule % PAGE_FLUSH_GRANULE == 0;
            let end_info = if periodic_flush {
                PacketWriteEndInfo::EndPage
            } else {
                PacketWriteEndInfo::NormalPacket
            };
            self.writer
                .write_packet(packet.to_vec(), self.serial, end_info, self.granule)
                .map_err(Error::Io)?;
        }
        self.writer.inner_mut().flush().map_err(Error::Io)?;
        Ok(())
    }

    /// Test-only resume that injects a deterministic `pause_frames` count rather
    /// than measuring wall-clock, so a pause gap can be exercised without a
    /// real sleep. It runs the **same** `finish_resume` silent-frame synthesis
    /// `resume()` uses, so a regression that drops the pause silence fails the
    /// test that drives this seam (unlike a test that merely pushes a silence
    /// run through `push_samples`, which exercises only the codec).
    #[cfg(test)]
    pub fn resume_with_pause_frames(&mut self, pause_frames: u64) -> Result<()> {
        match self.pause_state {
            PauseState::Paused { .. } => {}
            PauseState::Recording => {
                return Err(Error::InvalidState("resume called while not paused"))
            }
        }
        let pause_ms = pause_frames * (FRAME_SAMPLES as u64 * 1000 / SAMPLE_RATE as u64);
        self.finish_resume(pause_frames, pause_ms)
    }

    /// Flush remaining samples as a zero-padded frame and end the Ogg stream.
    /// Returns where the recording was paused.
    pub fn finalise(mut self) -> Result<Vec<AudioPause>> {
        self.write_headers()?;

        if !self.pending.is_empty() {
            let mut padded = self.pending.drain(..).collect::<Vec<_>>();
            padded.resize(FRAME_SAMPLES, 0.0f32);
            self.encode_frame_end(padded)?;
        } else {
            // Write a silent final frame so the stream is never empty.
            let silent = vec![0.0f32; FRAME_SAMPLES];
            self.encode_frame_end(silent)?;
        }

        Ok(self.pauses)
    }

    /// Encode one full frame and append it to the Ogg stream (non-final).
    fn encode_frame(&mut self, frame: &[f32]) -> Result<()> {
        debug_assert_eq!(frame.len(), FRAME_SAMPLES);

        let n = self.encoder.encode_float(frame, &mut self.scratch)?;
        let packet = self.scratch[..n].to_vec();

        self.granule += GRANULE_PER_FRAME;

        // Every PAGE_FLUSH_GRANULE units (1 s), close the page and flush the
        // writer so the completed pages reach the OS (#0024). A page that
        // fills by lacing alone closes identically; the flush is what makes
        // the close durable past a `BufWriter`.
        let periodic_flush = self.granule % PAGE_FLUSH_GRANULE == 0;
        let end_info = if periodic_flush {
            PacketWriteEndInfo::EndPage
        } else {
            PacketWriteEndInfo::NormalPacket
        };

        self.writer
            .write_packet(packet, self.serial, end_info, self.granule)
            .map_err(Error::Io)?;

        if periodic_flush {
            self.writer.inner_mut().flush().map_err(Error::Io)?;
        }

        Ok(())
    }

    /// Encode the final frame and write `EndStream`.
    fn encode_frame_end(&mut self, frame: Vec<f32>) -> Result<()> {
        debug_assert_eq!(frame.len(), FRAME_SAMPLES);

        let n = self.encoder.encode_float(&frame, &mut self.scratch)?;
        let packet = self.scratch[..n].to_vec();

        self.granule += GRANULE_PER_FRAME;

        self.writer
            .write_packet(
                packet,
                self.serial,
                PacketWriteEndInfo::EndStream,
                self.granule,
            )
            .map_err(Error::Io)?;

        // Make the EOS page (and everything before it) durable (#0024).
        self.writer.inner_mut().flush().map_err(Error::Io)?;

        Ok(())
    }

    /// The current granule position (total decoded samples, including silence
    /// frames written for pause gaps).
    pub fn granule(&self) -> u64 {
        self.granule
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufWriter;

    /// #0024 regression over the production-shaped target: a `BufWriter`
    /// (large capacity, so it never flushes on its own) around the sink.
    /// Mid-recording, the bytes visible *through* the BufWriter must already
    /// decode — the periodic page close flushes them, so a kill before
    /// `finalise` keeps a recoverable prefix. After `finalise`, the stream
    /// must end with a valid EOS page at an exact 48 kHz granule multiple.
    #[test]
    fn periodic_flush_survives_kill_and_finalise_emits_eos() {
        let mut sink = Vec::<u8>::new();
        let mut enc =
            OggOpusEncoder::new(BufWriter::with_capacity(1 << 20, &mut sink)).expect("encoder");

        // 125 frames = 2.5 s. Flushes fire at frames 50 and 100, so exactly
        // 2 s of pages are visible before finalise; 101–125 sit in the buffer.
        let samples: Vec<f32> = (0..40_000).map(|i| (i as f32 * 0.02).sin() * 0.5).collect();
        enc.push_samples(&samples).expect("push");

        // Inspect what the BufWriter has handed to the sink so far.
        let decoded = crate::reader::decode_opus_ogg_for_test(enc.writer.inner().get_ref())
            .expect("tolerant decode of flushed prefix");
        assert!(decoded.truncated);
        let secs = decoded.pcm.len() as f64 / SAMPLE_RATE as f64;
        assert!(
            (secs - 2.0).abs() <= 0.5,
            "flushed prefix decoded {secs:.3} s; expected ~2 s (frame-100 flush point)"
        );

        enc.finalise().expect("finalise");
        // `finalise` consumed the encoder; its BufWriter dropped (flushing),
        // and the EOS flush already pushed everything into `sink`.

        // Walk pages: the stream must end with an EOS-flagged page whose
        // granule is a nonzero multiple of the 48 kHz frame increment.
        let mut pos = 0;
        let mut saw_eos = false;
        while pos < sink.len() {
            assert!(pos + 27 <= sink.len(), "truncated page header at {pos}");
            assert_eq!(&sink[pos..pos + 4], b"OggS", "bad capture pattern at {pos}");
            let seg_count = sink[pos + 26] as usize;
            assert!(
                pos + 27 + seg_count <= sink.len(),
                "truncated lacing at {pos}"
            );
            let body: usize = sink[pos + 27..pos + 27 + seg_count]
                .iter()
                .map(|&s| s as usize)
                .sum();
            assert!(
                pos + 27 + seg_count + body <= sink.len(),
                "truncated body at {pos}"
            );
            if sink[pos + 5] & 0x04 != 0 {
                saw_eos = true;
                let granule =
                    u64::from_le_bytes(sink[pos + 6..pos + 14].try_into().expect("granule"));
                assert!(
                    granule > 0 && granule % GRANULE_PER_FRAME == 0,
                    "EOS granule {granule} not a 48 kHz frame multiple"
                );
            }
            pos += 27 + seg_count + body;
        }
        assert!(saw_eos, "no EOS page after finalise");
    }

    /// A long-pause resume must stay cheap: synthesising 885,000 frames (5 h of
    /// pause silence) through the real `finish_resume` path into a
    /// `BufWriter<tempfile>` (the production shape) must not stall. Before the
    /// warm-up + packet-reuse fix this took ~81 s in release and starved the
    /// drain loop. `#[ignore]`d: the slow case, run explicitly
    /// (`cargo test -p persistence long_pause_resume_cost -- --ignored`).
    #[test]
    #[ignore = "slow: 885k-frame pause synthesis (release-timing bound)"]
    fn long_pause_resume_cost() {
        let start = std::time::Instant::now();
        let dir = tempfile::tempdir().expect("tempdir");
        let file = std::fs::File::create(dir.path().join("audio.opus")).expect("create file");
        let writer = std::io::BufWriter::new(file);

        let mut enc = OggOpusEncoder::new(writer).expect("encoder");
        // 1 s of real audio first, so the pause synthesises over a live stream.
        let samples: Vec<f32> = (0..SAMPLE_RATE as usize)
            .map(|i| (i as f32 * 0.02).sin() * 0.5)
            .collect();
        enc.push_samples(&samples).expect("push");
        enc.pause().expect("pause");
        // 885,000 frames = 5 h of pause silence.
        enc.resume_with_pause_frames(885_000).expect("resume");
        enc.push_samples(&samples).expect("post-pause push");
        enc.finalise().expect("finalise");

        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "885,000-frame pause synthesis took {elapsed:?}; expected < 5 s"
        );
    }

    /// A multi-thousand-frame pause resume: finalise, decode, and assert the
    /// exact sample count (pause-including), that the paused span decodes to
    /// near-silence, and that audio pushed after the resume survives.
    #[test]
    fn long_pause_resume_keeps_length_silence_and_following_audio() {
        const PAUSE_FRAMES: u64 = 4_000; // 4,000 × 320 = 1,280,000 samples = 80 s
        let pause_samples = PAUSE_FRAMES as usize * FRAME_SAMPLES;
        let pre = vec![0.5f32; FRAME_SAMPLES * 2]; // 2 frames = 640 samples
        let post = vec![0.5f32; FRAME_SAMPLES * 50];

        let mut buf = Vec::<u8>::new();
        let mut enc = OggOpusEncoder::new(&mut buf).expect("encoder");
        enc.push_samples(&pre).expect("pre-pause");
        enc.pause().expect("pause");
        enc.resume_with_pause_frames(PAUSE_FRAMES)
            .expect("resume with injected pause frames");
        enc.push_samples(&post).expect("post-pause");
        enc.finalise().expect("finalise");

        let decoded = crate::reader::decode_opus_ogg_for_test(&buf)
            .expect("decode")
            .pcm;

        // Exact sample count. Every encoded frame contributes exactly one
        // 320-sample decode (the reused silence packet is a valid single-frame
        // packet), `finalise` appends exactly one zero-padded frame, and the
        // decoder trims the encoder lookahead declared as pre-skip in OpusHead.
        // No frame may be dropped or duplicated.
        const LOOKAHEAD: usize = 104; // 6.5 ms
        let frames = 2 + PAUSE_FRAMES as usize + 50 + 1; // pre + pause + post + final pad
        let expected = frames * FRAME_SAMPLES - LOOKAHEAD;
        assert_eq!(
            decoded.len(),
            expected,
            "decoded {} samples, expected exactly {}",
            decoded.len(),
            expected
        );

        // The paused span must decode to near-silence. Sample its centre half,
        // away from the speech/silence boundaries where codec ringing is largest.
        let sil_start = pre.len() + pause_samples / 4;
        let sil_end = pre.len() + (pause_samples * 3) / 4;
        let max_abs = decoded[sil_start..sil_end]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            max_abs < 0.02,
            "paused span must decode to ~silence; peak amplitude {max_abs}"
        );

        // Audio after the resume must survive: the tail of the decoded buffer
        // (inside the post-resume push region) is clearly non-silent.
        let tail_peak = decoded[decoded.len() - post.len() / 2..]
            .iter()
            .fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            tail_peak > 0.1,
            "post-resume audio must be preserved; tail peak was {tail_peak}"
        );
    }
}
