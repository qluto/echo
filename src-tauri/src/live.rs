//! Live capture shared by the meeting companion and meeting standby:
//! microphone + system audio, cut into chunks at pauses, transcribed as they
//! come, with the other side's voice picked up by the mic dropped as echo.
//!
//! ```text
//! [mic StreamingCapture]    ─┐
//! [SystemAudioCapture tap]  ─┴→ [audio_loop] → Chunker per source → chunks
//!                                    └→ (optional) mixed 16 kHz WAV      ↓
//!                                                  [asr_worker] → lines (source, start, end, text)
//! ```
//!
//! Chunks are cut at pauses, not picked out by a VAD (it misses audible speech
//! on some microphones). But the mic sits on room noise for minutes at a time,
//! and the engines hallucinate on noise (Whisper: "ご視聴ありがとうございました"),
//! so a chunk only reaches ASR when it stands out from the room's noise floor
//! or the VAD hears speech in it: speech is lost only if both miss it.

use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::time::Duration;

use anyhow::{anyhow, Result};
use crossbeam_channel as channel;
use hound::WavWriter;
use serde::Serialize;

use crate::audio_capture::StreamingCapture;
use crate::memo::{self, frame_dbfs, meter_level, to_i16};
use crate::partial::{append_text, quietest_cut};
use crate::system_audio::SystemAudioCapture;
use crate::vad::{VAD_FRAME_SIZE, VAD_SAMPLE_RATE};

pub const fn samples(sec: f64) -> usize {
    (sec * VAD_SAMPLE_RATE as f64) as usize
}

/// A chunk is cut at the first pause once it is this long…
const MIN_CHUNK_SAMPLES: usize = samples(4.0);
/// …and at the quietest point once it reaches this length.
const MAX_CHUNK_SAMPLES: usize = samples(15.0);
/// A pause is this long stretch below `pause_threshold`: `PAUSE_DROP_DB` below
/// the chunk's speech level, or in a noisy room, where nothing gets that quiet,
/// the lowest `PAUSE_FLOOR_SHARE` of the range from the noise floor to speech.
const PAUSE_FRAMES: usize = samples(0.5) / VAD_FRAME_SIZE;
const PAUSE_DROP_DB: f32 = 18.0;
const PAUSE_FLOOR_SHARE: f32 = 0.4;
/// With less than this between noise floor and "speech", there is no telling
/// them apart (steady noise, or talk that hasn't paused yet).
const MIN_SPEECH_RANGE_DB: f32 = 8.0;
const CUT_PROBE_SAMPLES: usize = samples(0.2);
const MIN_FINAL_CHUNK_SAMPLES: usize = samples(0.3);
/// A chunk with no frame above this is not sent to ASR at all.
const SILENT_DBFS: f32 = -55.0;
/// The noise floor is the 10th percentile frame level over this window…
const NOISE_WINDOW_FRAMES: usize = samples(30.0) / VAD_FRAME_SIZE;
/// …and a chunk "stands out" when this many frames (~160 ms) are this far above it.
const PROMINENCE_DB: f32 = 15.0;
const MIN_PROMINENT_FRAMES: usize = 5;
/// A prominent chunk the VAD hears no speech in is still transcribed (Silero
/// misses audible speech on some microphones), but its line is kept only with
/// at least this many letters: missed speech gives a full sentence, while
/// keyboard clicks and other noise come back as a word or two ("キュウリ").
const MIN_UNHEARD_LETTERS: usize = 6;
/// The other side counts as talking during a mic chunk when this share of
/// its frames is louder than `OTHERS_ACTIVE_DBFS`.
const OTHERS_ACTIVE_DBFS: f32 = -45.0;
const OTHERS_ACTIVE_SHARE: f64 = 0.3;
/// How much of the other side's loudness history is kept for that check
/// (mic chunks are at most `MAX_CHUNK_SAMPLES` long and arrive in step).
const OTHERS_HISTORY_FRAMES: usize = samples(120.0) / VAD_FRAME_SIZE;
/// The mic is hearing the speakers when its loudness rises and falls with the
/// other side's. Over n frames the two must correlate by at least this / √n
/// (4 s: 0.67, 8 s: 0.47, 15 s: 0.35): the shorter the stretch, the more alike
/// unrelated speech looks. It matched in 1% of real, unrelated chunks…
const ECHO_CORRELATION: f32 = 7.5;
/// …at some delay in this range: the system audio stream starts after the mic's,
/// and the sound takes a while to come back (Bluetooth speakers: ~0.2 s).
const ECHO_MIN_LAG_FRAMES: isize = -(samples(0.1) as isize) / VAD_FRAME_SIZE as isize;
const ECHO_MAX_LAG_FRAMES: isize = (samples(2.0) / VAD_FRAME_SIZE) as isize;
/// Levels below this are as good as silence; without it, digital silence
/// (-120 dBFS) would outweigh everything else in the correlation.
const ECHO_LEVEL_FLOOR_DBFS: f32 = -60.0;
/// Once heard, an echo stays possible for this much more of the mic chunks the
/// other side talks in: while the user talks too, their own voice hides it.
/// Time the other side is quiet doesn't count; it says nothing about echo.
const ECHO_MEMORY_FRAMES: usize = samples(120.0) / VAD_FRAME_SIZE;
/// A mic line counts as an echo of the speakers when this share of its
/// character bigrams appears in what the other side said around it.
const ECHO_CONTAINMENT: f64 = 0.6;
const ECHO_MARGIN_SEC: f64 = 3.0;
/// The other side's lines are kept this long (behind its transcript's end)
/// for checking held mic lines against.
const OTHERS_LINES_KEEP_SEC: f64 = 120.0;

const FIRST_FRAME_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The microphone: the user.
    Me,
    /// System audio: whatever the Mac plays (the other side of a call, a video…).
    Others,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Self::Me => "自分",
            Self::Others => "相手",
        }
    }

    pub(crate) fn index(self) -> usize {
        self as usize
    }
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------

/// The running captures. Stopping (or dropping) them closes their frame
/// channels, which lets `audio_loop` flush and the rest of the pipeline drain.
pub struct Captures {
    mic: Option<StreamingCapture>,
    system: Option<SystemAudioCapture>,
}

impl Captures {
    pub fn has_system(&self) -> bool {
        self.system.is_some()
    }

    pub fn stop(&mut self) {
        if let Some(mut mic) = self.mic.take() {
            mic.stop();
        }
        self.system.take();
    }
}

impl Drop for Captures {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The frame streams of `Captures`, consumed by `audio_loop` (or by meeting
/// standby, which hands them on to a meeting).
pub struct Inputs {
    /// Frames already received, delivered before the live streams.
    backlog: VecDeque<(Source, Vec<f32>)>,
    mic_rx: channel::Receiver<Vec<f32>>,
    sys_rx: channel::Receiver<Vec<f32>>,
    has_system: bool,
    mic_open: bool,
    sys_open: bool,
    /// Frames delivered per source.
    delivered: [usize; 2],
}

impl Inputs {
    fn new(
        first: Vec<f32>,
        mic_rx: channel::Receiver<Vec<f32>>,
        sys_rx: channel::Receiver<Vec<f32>>,
        has_system: bool,
    ) -> Self {
        Self {
            backlog: VecDeque::from([(Source::Me, first)]),
            mic_rx,
            sys_rx,
            has_system,
            mic_open: true,
            sys_open: has_system,
            delivered: [0, 0],
        }
    }

    /// Recorded streams fed as if captured; `first` is the mic's first frame.
    #[cfg(test)]
    pub fn for_test(
        first: Vec<f32>,
        mic_rx: channel::Receiver<Vec<f32>>,
        sys_rx: channel::Receiver<Vec<f32>>,
    ) -> Self {
        Self::new(first, mic_rx, sys_rx, true)
    }

    /// Only these frames (in arrival order), as if the captures then stopped.
    #[cfg(test)]
    pub fn from_frames(frames: impl IntoIterator<Item = (Source, Vec<f32>)>) -> Self {
        Self {
            backlog: frames.into_iter().collect(),
            mic_rx: channel::never(),
            sys_rx: channel::never(),
            has_system: true,
            mic_open: false,
            sys_open: false,
            delivered: [0, 0],
        }
    }

    /// The next frame, in arrival order; None once both captures have stopped.
    pub fn next_frame(&mut self) -> Option<(Source, Vec<f32>)> {
        let next = self.receive();
        if let Some((source, _)) = &next {
            self.delivered[source.index()] += 1;
        }
        next
    }

    fn receive(&mut self) -> Option<(Source, Vec<f32>)> {
        if let Some(frame) = self.backlog.pop_front() {
            return Some(frame);
        }
        // When frames have piled up in both channels (while a meeting starts),
        // take them from the source that is behind: `select!` picks at random,
        // and a source a second ahead looks to the mixer like the other stalled.
        let behind = if self.delivered[0] <= self.delivered[1] { [Source::Me, Source::Others] } else { [Source::Others, Source::Me] };
        for source in behind {
            let (open, rx) = match source {
                Source::Me => (self.mic_open, &self.mic_rx),
                Source::Others => (self.sys_open, &self.sys_rx),
            };
            if let Some(frame) = open.then(|| rx.try_recv().ok()).flatten() {
                return Some((source, frame));
            }
        }
        let never = channel::never::<Vec<f32>>();
        while self.mic_open || self.sys_open {
            channel::select! {
                recv(if self.mic_open { &self.mic_rx } else { &never }) -> msg => match msg {
                    Ok(frame) => return Some((Source::Me, frame)),
                    Err(_) => self.mic_open = false,
                },
                recv(if self.sys_open { &self.sys_rx } else { &never }) -> msg => match msg {
                    Ok(frame) => return Some((Source::Others, frame)),
                    Err(_) => self.sys_open = false,
                },
            }
        }
        None
    }

    /// Deliver `frames` (in arrival order) before anything not yet delivered.
    pub fn prepend(&mut self, frames: impl IntoIterator<Item = (Source, Vec<f32>)>) {
        let rest = std::mem::take(&mut self.backlog);
        self.backlog = frames.into_iter().chain(rest).collect();
    }
}

/// Start the microphone and the system audio tap. Fails if the microphone
/// delivers no audio; system audio is optional: when it can't start, the
/// third value says why and only the mic is captured.
pub fn start_captures(device_name: Option<String>) -> Result<(Captures, Inputs, Option<String>)> {
    let (mic_tx, mic_rx) = channel::bounded::<Vec<f32>>(256);
    let mut mic = StreamingCapture::start(device_name, mic_tx)?;
    let first = match mic_rx.recv_timeout(FIRST_FRAME_TIMEOUT) {
        Ok(frame) => frame,
        Err(_) => {
            mic.stop();
            return Err(anyhow!("No audio from the input device (check the microphone permission)"));
        }
    };

    let (sys_tx, sys_rx) = channel::bounded::<Vec<f32>>(256);
    let (system, sys_rx, system_error) = match SystemAudioCapture::start(sys_tx) {
        Ok(capture) => (Some(capture), sys_rx, None),
        Err(e) => {
            log::warn!("System audio capture unavailable: {e:#}");
            (None, channel::never(), Some(format!("{e:#}")))
        }
    };
    let has_system = system.is_some();
    Ok((Captures { mic: Some(mic), system }, Inputs::new(first, mic_rx, sys_rx, has_system), system_error))
}

// ---------------------------------------------------------------------------
// Chunking
// ---------------------------------------------------------------------------

pub struct Chunk {
    source: Source,
    /// Offset of the first sample within this source's stream.
    start: usize,
    samples: Vec<f32>,
    /// No frame is loud enough to hold speech.
    silent: bool,
    /// Clearly louder than the noise floor; otherwise ASR runs only if the VAD hears speech.
    prominent: bool,
    /// (Mic chunks) the other side was audible during it and the mic has been
    /// hearing them, so it may contain their voice coming out of the speakers.
    may_echo: bool,
}

impl Chunk {
    fn start_sec(&self) -> f64 {
        self.start as f64 / VAD_SAMPLE_RATE as f64
    }

    fn end_sec(&self) -> f64 {
        (self.start + self.samples.len()) as f64 / VAD_SAMPLE_RATE as f64
    }
}

/// Cuts one source's frame stream into contiguous chunks at pauses.
struct Chunker {
    source: Source,
    start: usize,
    buf: Vec<f32>,
    /// dBFS of each `VAD_FRAME_SIZE` frame in `buf`.
    frame_db: Vec<f32>,
    /// dBFS of the last `NOISE_WINDOW_FRAMES` frames, across chunks.
    recent_db: VecDeque<f32>,
}

impl Chunker {
    fn new(source: Source) -> Self {
        Self {
            source,
            start: 0,
            buf: Vec::with_capacity(MAX_CHUNK_SAMPLES),
            frame_db: Vec::new(),
            recent_db: VecDeque::with_capacity(NOISE_WINDOW_FRAMES + 1),
        }
    }

    /// Add one frame (`VAD_FRAME_SIZE` samples); returns a chunk when one is cut.
    fn push(&mut self, frame: &[f32]) -> Option<Chunk> {
        self.buf.extend_from_slice(frame);
        let db = frame_dbfs(frame);
        self.frame_db.push(db);
        self.recent_db.push_back(db);
        if self.recent_db.len() > NOISE_WINDOW_FRAMES {
            self.recent_db.pop_front();
        }
        if self.buf.len() >= MAX_CHUNK_SAMPLES {
            let cut = quietest_cut(&self.buf, MIN_CHUNK_SAMPLES, MAX_CHUNK_SAMPLES, CUT_PROBE_SAMPLES);
            return Some(self.cut(cut));
        }
        if self.buf.len() >= MIN_CHUNK_SAMPLES && self.ends_in_pause() {
            // Keep half the pause as the next chunk's lead-in.
            let cut = self.buf.len() - PAUSE_FRAMES * VAD_FRAME_SIZE / 2;
            return Some(self.cut(cut));
        }
        None
    }

    /// The rest of the stream, if it is long enough to hold a word.
    fn flush(&mut self) -> Option<Chunk> {
        if self.buf.len() < MIN_FINAL_CHUNK_SAMPLES {
            return None;
        }
        Some(self.cut(self.buf.len()))
    }

    /// The room's noise level: what the quietest tenth of the last 30 s stays under.
    fn noise_floor(&mut self) -> f32 {
        percentile(self.recent_db.make_contiguous(), 0.1)
    }

    fn ends_in_pause(&mut self) -> bool {
        if self.frame_db.len() <= PAUSE_FRAMES {
            return false;
        }
        let speech = percentile(&self.frame_db, 0.9);
        if speech < SILENT_DBFS {
            return false;
        }
        let threshold = pause_threshold(speech, self.noise_floor());
        self.frame_db[self.frame_db.len() - PAUSE_FRAMES..]
            .iter()
            .all(|&db| db < threshold)
    }

    fn cut(&mut self, at: usize) -> Chunk {
        let rest = self.buf.split_off(at);
        let samples = std::mem::replace(&mut self.buf, rest);
        let floor = self.noise_floor();
        let frames = at.div_ceil(VAD_FRAME_SIZE).min(self.frame_db.len());
        let chunk_db = &self.frame_db[..frames];
        let silent = chunk_db.iter().all(|&db| db < SILENT_DBFS);
        let prominent = chunk_db.iter().filter(|&&db| db >= floor + PROMINENCE_DB).count() >= MIN_PROMINENT_FRAMES;
        // Frames straddling the cut are counted on both sides; harmless for a level.
        self.frame_db.drain(..at / VAD_FRAME_SIZE);
        let chunk = Chunk { source: self.source, start: self.start, samples, silent, prominent, may_echo: false };
        self.start += at;
        chunk
    }
}

/// Frames below this level (dBFS) are a pause, not speech.
fn pause_threshold(speech: f32, floor: f32) -> f32 {
    let fixed = speech - PAUSE_DROP_DB;
    let range = speech - floor;
    if range < MIN_SPEECH_RANGE_DB {
        return fixed;
    }
    fixed.max(floor + PAUSE_FLOOR_SHARE * range)
}

fn percentile(values: &[f32], p: f64) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Tells which mic chunks may contain the other side's voice, from the
/// loudness of both streams. With headphones none do, whatever the other side
/// says, so the user's lines need not wait for its transcript (bar the odd
/// chance match).
#[derive(Default)]
struct EchoDetector {
    /// Frame index of `others_db[0]` within the system audio stream.
    base: usize,
    /// dBFS of the other side's recent frames.
    others_db: VecDeque<f32>,
    /// What is left of `ECHO_MEMORY_FRAMES` since an echo was last heard.
    memory: usize,
}

impl EchoDetector {
    fn push_others(&mut self, dbfs: f32) {
        self.others_db.push_back(dbfs);
        if self.others_db.len() > OTHERS_HISTORY_FRAMES {
            self.others_db.pop_front();
            self.base += 1;
        }
    }

    /// Whether the mic chunk `samples` starting at frame `from` may contain an echo.
    fn may_echo(&mut self, from: usize, samples: &[f32]) -> bool {
        let frames = samples.len() / VAD_FRAME_SIZE;
        if !self.others_active(from, from + frames) {
            return false;
        }
        let mic_db: Vec<f32> = samples.chunks_exact(VAD_FRAME_SIZE).map(frame_dbfs).collect();
        if self.follows_others(from, &mic_db) {
            self.memory = ECHO_MEMORY_FRAMES;
            return true;
        }
        let possible = self.memory > 0;
        self.memory = self.memory.saturating_sub(frames);
        possible
    }

    /// Whether the other side was talking during frames `from..to`.
    fn others_active(&self, from: usize, to: usize) -> bool {
        let from = from.max(self.base);
        let to = to.min(self.base + self.others_db.len());
        if from >= to {
            return false;
        }
        let loud = self.others_db.range(from - self.base..to - self.base).filter(|&&db| db > OTHERS_ACTIVE_DBFS).count();
        loud as f64 / (to - from) as f64 >= OTHERS_ACTIVE_SHARE
    }

    /// Whether the mic's loudness from frame `from` on follows the other side's
    /// at some delay. Delays that leave less than half the chunk to compare are skipped.
    fn follows_others(&self, from: usize, mic_db: &[f32]) -> bool {
        let level = |db: &f32| db.max(ECHO_LEVEL_FLOOR_DBFS);
        (ECHO_MIN_LAG_FRAMES..=ECHO_MAX_LAG_FRAMES).any(|lag| {
            // Mic frame `from + k` against the other side's `lag` frames earlier.
            let offset = from as isize - lag - self.base as isize;
            let first = (-offset).max(0) as usize;
            let last = (self.others_db.len() as isize - offset).clamp(0, mic_db.len() as isize) as usize;
            if last <= first || (last - first) * 2 < mic_db.len() {
                return false;
            }
            let others = self.others_db.range((first as isize + offset) as usize..(last as isize + offset) as usize);
            let needed = ECHO_CORRELATION / ((last - first) as f32).sqrt();
            correlation(mic_db[first..last].iter().map(level), others.map(level)) >= needed
        })
    }
}

/// Pearson correlation of two series of the same length (0 if either is constant).
fn correlation(a: impl Iterator<Item = f32>, b: impl Iterator<Item = f32>) -> f32 {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (x, y) in a.zip(b) {
        let (x, y) = (x as f64, y as f64);
        n += 1.0;
        sa += x;
        sb += y;
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    // n² × the variances (the tolerance absorbs rounding on a constant series).
    let (va, vb) = (n * saa - sa * sa, n * sbb - sb * sb);
    if va <= 1e-6 * n * n || vb <= 1e-6 * n * n {
        return 0.0;
    }
    ((n * sab - sa * sb) / (va * vb).sqrt()) as f32
}

// ---------------------------------------------------------------------------
// Audio thread: levels, chunking, optional mixed recording
// ---------------------------------------------------------------------------

/// What the audio thread reports to its owner.
pub trait AudioObserver {
    /// Every captured frame, before chunking: its meter level and dBFS.
    fn on_frame(&self, _source: Source, _level: f32, _dbfs: f32) {}
}

/// Chunk both sources until their captures stop, sending each chunk to the
/// ASR worker. With a `writer`, also record both sources mixed into it.
/// Never waits on ASR (`chunk_tx` should be unbounded).
pub fn audio_loop(
    mut inputs: Inputs,
    chunk_tx: channel::Sender<Chunk>,
    mut writer: Option<WavWriter<BufWriter<File>>>,
    observer: &impl AudioObserver,
) -> Result<()> {
    let has_system = inputs.has_system;
    let mut chunkers = [Chunker::new(Source::Me), Chunker::new(Source::Others)];
    let mut echo = EchoDetector::default();
    // Samples not yet mixed into the recording, per source.
    let mut pending: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut since_flush = 0usize;

    let send = |mut chunk: Chunk, echo: &mut EchoDetector| {
        if chunk.source == Source::Me && !chunk.silent {
            chunk.may_echo = echo.may_echo(chunk.start / VAD_FRAME_SIZE, &chunk.samples);
        }
        let _ = chunk_tx.send(chunk);
    };

    while let Some((source, frame)) = inputs.next_frame() {
        let i = source.index();
        let dbfs = frame_dbfs(&frame);
        observer.on_frame(source, meter_level(&frame), dbfs);
        if source == Source::Others {
            echo.push_others(dbfs);
        }

        if let Some(chunk) = chunkers[i].push(&frame) {
            send(chunk, &mut echo);
        }

        let Some(writer) = writer.as_mut() else { continue };
        pending[i].extend_from_slice(&frame);
        // Mix what both sources have delivered. A source that falls more than
        // a second behind (stalled tap, no system audio) is padded with silence.
        let [mic_pending, sys_pending] = &mut pending;
        let lag_limit = samples(1.0);
        if !has_system || sys_pending.len() + lag_limit < mic_pending.len() {
            sys_pending.resize(mic_pending.len(), 0.0);
        } else if mic_pending.len() + lag_limit < sys_pending.len() {
            mic_pending.resize(sys_pending.len(), 0.0);
        }
        let n = mic_pending.len().min(sys_pending.len());
        if n > 0 {
            for (m, s) in mic_pending.drain(..n).zip(sys_pending.drain(..n)) {
                writer.write_sample(to_i16(m + s))?;
            }
            since_flush += n;
            if since_flush >= memo::FLUSH_INTERVAL_SAMPLES {
                writer.flush()?;
                since_flush = 0;
            }
        }
    }

    for chunker in &mut chunkers {
        if let Some(chunk) = chunker.flush() {
            send(chunk, &mut echo);
        }
    }
    if let Some(mut writer) = writer {
        let [mic_pending, sys_pending] = pending;
        let n = mic_pending.len().max(sys_pending.len());
        let pad = |mut v: Vec<f32>| {
            v.resize(n, 0.0);
            v
        };
        for (m, s) in pad(mic_pending).into_iter().zip(pad(sys_pending)) {
            writer.write_sample(to_i16(m + s))?;
        }
        writer.finalize()?;
    }
    log::info!("Live audio thread exiting");
    Ok(())
}

// ---------------------------------------------------------------------------
// ASR worker
// ---------------------------------------------------------------------------

/// One transcribed chunk.
#[derive(Debug, Clone)]
pub struct Line {
    pub source: Source,
    /// Seconds since capture started.
    pub start: f64,
    pub end: f64,
    pub text: String,
}

fn bigrams(text: &str) -> Vec<(char, char)> {
    let chars: Vec<char> = text
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    chars.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Whether `mine` (a mic line) is mostly the other side's speech picked up
/// from the speakers: most of its character bigrams occur in `theirs`.
fn is_echo(mine: &str, theirs: &str) -> bool {
    let mine = bigrams(mine);
    if mine.is_empty() {
        return false;
    }
    let theirs: std::collections::HashSet<_> = bigrams(theirs).into_iter().collect();
    let shared = mine.iter().filter(|b| theirs.contains(b)).count();
    shared as f64 / mine.len() as f64 >= ECHO_CONTAINMENT
}

/// The text of a non-silent chunk, or "" when it is not speech.
/// `has_speech` runs the VAD over 16 kHz mono samples and `transcribe` the ASR.
///
/// The VAD is a second opinion, not a gate: a chunk it hears speech in is
/// always kept. One it hears none in is skipped if it doesn't stand out from
/// the noise floor, and otherwise transcribed but kept only with at least
/// `MIN_UNHEARD_LETTERS` letters.
fn recognize(
    chunk: &Chunk,
    has_speech: &mut impl FnMut(&[f32]) -> Result<bool>,
    transcribe: &mut impl FnMut(&[f32]) -> Result<String>,
) -> Result<String> {
    let speech = has_speech(&chunk.samples).unwrap_or_else(|e| {
        log::warn!("VAD failed ({e:#}); treating the chunk as speech");
        true
    });
    if !speech && !chunk.prominent {
        return Ok(String::new());
    }
    let text = transcribe(&chunk.samples)?.trim().to_string();
    let letters = text.chars().filter(|c| c.is_alphanumeric()).count();
    if !speech && letters > 0 && letters < MIN_UNHEARD_LETTERS {
        log::info!("Dropped as noise (VAD heard no speech): {text:?}");
        return Ok(String::new());
    }
    Ok(text)
}

/// Transcribe chunks as they come until the audio thread is done (see
/// `recognize` for `has_speech` and `transcribe`), handing each non-empty
/// line to `on_line`. A mic line that may contain an echo of the other side is
/// held until the other side's transcript covers its time, and dropped if it
/// is one.
pub fn asr_worker(
    chunks: impl IntoIterator<Item = Chunk>,
    mut has_speech: impl FnMut(&[f32]) -> Result<bool>,
    mut transcribe: impl FnMut(&[f32]) -> Result<String>,
    mut on_line: impl FnMut(Line),
) {
    let mut held: Vec<Line> = Vec::new();
    // The other side's recent lines, and how far its stream is transcribed (seconds).
    let mut theirs: VecDeque<Line> = VecDeque::new();
    let mut others_done = 0.0f64;

    // Publish held lines the other side's transcript now covers, dropping echoes.
    let release = |held: &mut Vec<Line>, theirs: &VecDeque<Line>, upto: f64, on_line: &mut dyn FnMut(Line)| {
        let ready: Vec<Line>;
        (ready, *held) = std::mem::take(held).into_iter().partition(|h| h.end <= upto);
        for h in ready {
            let mut around = String::new();
            for l in theirs
                .iter()
                .filter(|l| l.end > h.start - ECHO_MARGIN_SEC && l.start < h.end + ECHO_MARGIN_SEC)
            {
                append_text(&mut around, &l.text);
            }
            if is_echo(&h.text, &around) {
                log::info!("Dropped mic line as speaker echo: {}", h.text);
            } else {
                on_line(h);
            }
        }
    };

    for chunk in chunks {
        let (start, end) = (chunk.start_sec(), chunk.end_sec());
        let text = if chunk.silent {
            String::new()
        } else {
            match recognize(&chunk, &mut has_speech, &mut transcribe) {
                Ok(text) => text,
                Err(e) => {
                    log::error!("Chunk transcription failed: {e:#}");
                    String::new()
                }
            }
        };
        let line = Line { source: chunk.source, start, end, text };

        match chunk.source {
            Source::Others => {
                if !line.text.is_empty() {
                    theirs.push_back(line.clone());
                    on_line(line);
                }
                others_done = others_done.max(end);
                release(&mut held, &theirs, others_done, &mut on_line);
                while theirs.front().is_some_and(|l| l.end < others_done - OTHERS_LINES_KEEP_SEC) {
                    theirs.pop_front();
                }
            }
            Source::Me if line.text.is_empty() => {}
            Source::Me if chunk.may_echo => held.push(line),
            Source::Me => on_line(line),
        }
    }
    // Everything is transcribed: check what is still held against what we have.
    release(&mut held, &theirs, f64::INFINITY, &mut on_line);
    log::info!("Live ASR worker exiting");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f64, amplitude: f32) -> Vec<f32> {
        (0..samples(seconds))
            .map(|i| amplitude * (i as f32 / VAD_SAMPLE_RATE as f32 * 220.0 * std::f32::consts::TAU).sin())
            .collect()
    }

    /// Feed `audio` frame by frame; return every chunk's `(start, end, silent, prominent)`.
    fn chunks_of(audio: &[f32]) -> Vec<(f64, f64, bool, bool)> {
        let mut chunker = Chunker::new(Source::Me);
        let mut out = Vec::new();
        let mut take = |c: Chunk| out.push((c.start_sec(), c.end_sec(), c.silent, c.prominent));
        for frame in audio.chunks(VAD_FRAME_SIZE) {
            if let Some(c) = chunker.push(frame) {
                take(c);
            }
        }
        if let Some(c) = chunker.flush() {
            take(c);
        }
        out
    }

    fn chunk_all(audio: &[f32]) -> Vec<(f64, f64, bool)> {
        chunks_of(audio).into_iter().map(|(s, e, silent, _)| (s, e, silent)).collect()
    }

    /// Steady noise at about `db` dBFS RMS.
    fn noise(seconds: f64, db: f32) -> Vec<f32> {
        let amp = 10f32.powf(db / 20.0) * 3f32.sqrt();
        let mut x = 0x2545_f491u32;
        (0..samples(seconds))
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    #[test]
    fn room_noise_does_not_stand_out_but_speech_over_it_does() {
        let mut audio = noise(40.0, -50.0);
        let quiet = chunks_of(&audio);
        assert!(quiet.iter().all(|c| !c.2 && !c.3), "{quiet:?}");
        // A "voice" 20 dB above the noise, after 30 s of room tone.
        for (s, t) in audio[samples(31.0)..samples(33.0)].iter_mut().zip(tone(2.0, 0.03)) {
            *s += t;
        }
        let chunks = chunks_of(&audio);
        let with_voice = chunks.iter().find(|c| c.0 <= 31.5 && c.1 >= 32.5).unwrap();
        assert!(with_voice.3, "{chunks:?}");
        assert_eq!(chunks.iter().filter(|c| c.3).count(), 1, "{chunks:?}");
    }

    #[test]
    fn chunks_are_cut_at_a_pause_after_the_minimum_length() {
        let mut audio = tone(5.0, 0.3);
        audio.extend(vec![0.0; samples(1.0)]);
        audio.extend(tone(3.0, 0.3));
        let chunks = chunk_all(&audio);
        assert_eq!(chunks.len(), 2, "{chunks:?}");
        // Cut inside the pause, which starts at 5.0 s.
        assert!((5.2..5.6).contains(&chunks[0].1), "{chunks:?}");
        assert_eq!(chunks[0].1, chunks[1].0);
        assert!((chunks[1].1 - 9.0).abs() < 0.05);
    }

    #[test]
    fn the_pause_threshold_follows_the_noise_floor() {
        // Quiet room: 18 dB below speech, wherever the floor is.
        assert_eq!(pause_threshold(-20.0, -70.0), -38.0);
        // Noise 14 dB below speech: nothing drops by 18 dB; the threshold sits above the noise.
        let noisy = pause_threshold(-26.0, -40.0);
        assert!((-36.0..-33.0).contains(&noisy), "{noisy}");
        // No contrast: not a reason to call it all a pause.
        assert_eq!(pause_threshold(-40.0, -44.0), -58.0);
    }

    #[test]
    fn a_pause_in_a_noisy_room_cuts() {
        // Speech 14 dB above the room, pausing at 6–7 s. It ends before the
        // maximum length, so only noticing the pause can cut it.
        let mut audio = noise(12.0, -40.0);
        let voice = 10f32.powf(-26.0 / 20.0) * 2f32.sqrt();
        for range in [1.0..6.0, 7.0..12.0] {
            let at = samples(range.start)..samples(range.end);
            for (s, t) in audio[at].iter_mut().zip(tone(5.0, voice)) {
                *s += t;
            }
        }
        let chunks = chunk_all(&audio);
        assert_eq!(chunks.len(), 2, "{chunks:?}");
        assert!((6.2..6.8).contains(&chunks[0].1), "{chunks:?}");
    }

    #[test]
    fn a_dip_that_stays_above_the_noise_is_not_a_pause() {
        // Between words the voice drops by 8 dB but not into the room's noise.
        let voice = |db: f32| 10f32.powf(db / 20.0) * 2f32.sqrt();
        let mut audio = noise(12.0, -44.0);
        for (from, to, db) in [(1.0, 6.0, -26.0), (6.0, 7.0, -34.0), (7.0, 11.0, -26.0)] {
            for (s, t) in audio[samples(from)..samples(to)].iter_mut().zip(tone(to - from, voice(db))) {
                *s += t;
            }
        }
        let chunks = chunk_all(&audio);
        assert!(chunks[0].1 > 11.0, "{chunks:?}");
    }

    #[test]
    fn a_short_pause_before_the_minimum_length_does_not_cut() {
        let mut audio = tone(2.0, 0.3);
        audio.extend(vec![0.0; samples(0.8)]);
        audio.extend(tone(2.0, 0.3));
        assert_eq!(chunk_all(&audio).len(), 1);
    }

    #[test]
    fn continuous_speech_is_cut_at_the_maximum_length() {
        let chunks = chunk_all(&tone(32.0, 0.3));
        assert!(chunks.iter().all(|(s, e, _)| e - s <= 15.0 + 1e-9), "{chunks:?}");
        assert_eq!(chunks.first().unwrap().0, 0.0);
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
        assert!((chunks.last().unwrap().1 - 32.0).abs() < 0.05);
    }

    #[test]
    fn silence_is_chunked_but_marked_silent() {
        let chunks = chunk_all(&vec![0.0; samples(20.0)]);
        assert!(chunks.iter().all(|c| c.2), "{chunks:?}");
        // Quiet speech is not "silent".
        let quiet = chunk_all(&tone(3.0, 0.005));
        assert!(!quiet[0].2, "{quiet:?}");
    }

    #[test]
    fn echo_is_detected_by_shared_bigrams() {
        let theirs = "来週の月曜までに見積もりを出してもらえますか。はい、お願いします";
        assert!(is_echo("来週の月曜までに見積もりを出して", theirs));
        assert!(!is_echo("わかりました、私が担当します", theirs));
        assert!(!is_echo("", theirs));
        assert!(is_echo("Send the Quote by Monday", "please send the quote by monday, thanks"));
    }

    /// Syllable-like loudness (dBFS per frame): 120–400 ms at -20 ± 6 dB with
    /// gaps at -70, different for every `seed`.
    fn talk(frames: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        let mut next = move |n: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x % n
        };
        let mut out = Vec::new();
        while out.len() < frames {
            let level = -26.0 + next(12) as f32;
            out.extend(std::iter::repeat_n(level, 4 + next(9) as usize));
            out.extend(std::iter::repeat_n(-70.0, 2 + next(8) as usize));
        }
        out.truncate(frames);
        out
    }

    /// Audio whose frames have these levels, over `room` dBFS of noise.
    fn audio_at(levels: &[f32], room: f32) -> Vec<f32> {
        let mut audio = noise(levels.len() as f64 * VAD_FRAME_SIZE as f64 / VAD_SAMPLE_RATE as f64, room);
        for (frame, db) in audio.chunks_mut(VAD_FRAME_SIZE).zip(levels) {
            for (s, t) in frame.iter_mut().zip(tone(0.032, 10f32.powf(db / 20.0) * 2f32.sqrt())) {
                *s += t;
            }
        }
        audio
    }

    /// `others` as the mic hears it: `lag` frames later and `db` quieter.
    fn echo_of(others: &[f32], lag: usize, db: f32) -> Vec<f32> {
        (0..others.len()).map(|i| if i < lag { -90.0 } else { others[i - lag] - db }).collect()
    }

    const CHUNK_FRAMES: usize = samples(8.0) / VAD_FRAME_SIZE;

    /// `may_echo` for each 8 s of mic audio against the other side's levels.
    fn may_echo(mic: &[f32], others: &[f32]) -> Vec<bool> {
        let mut echo = EchoDetector::default();
        let mut out = Vec::new();
        for (i, chunk) in mic.chunks_exact(CHUNK_FRAMES * VAD_FRAME_SIZE).enumerate() {
            others[i * CHUNK_FRAMES..(i + 1) * CHUNK_FRAMES].iter().for_each(|&db| echo.push_others(db));
            out.push(echo.may_echo(i * CHUNK_FRAMES, chunk));
        }
        out
    }

    #[test]
    fn speakers_picked_up_by_the_mic_may_echo() {
        let others = talk(3 * CHUNK_FRAMES, 11);
        // From a loud speaker nearby to a faint one, up to 1.5 s behind (late tap, Bluetooth).
        for (lag, db) in [(0, 6.0), (3, 12.0), (12, 20.0), (47, 12.0)] {
            let mic = audio_at(&echo_of(&others, lag, db), -60.0);
            assert_eq!(may_echo(&mic, &others), [true; 3], "lag {lag}, {db} dB");
        }
    }

    #[test]
    fn with_headphones_nothing_may_echo() {
        let others = talk(3 * CHUNK_FRAMES, 11);
        // The user talks at the same time, or sits there silently.
        assert_eq!(may_echo(&audio_at(&talk(others.len(), 97), -60.0), &others), [false; 3]);
        assert_eq!(may_echo(&noise(24.0, -50.0), &others), [false; 3]);
    }

    #[test]
    fn steady_noise_from_the_other_side_is_not_an_echo() {
        // Their line hisses above `OTHERS_ACTIVE_DBFS` all along.
        let others: Vec<f32> = noise(24.0, -40.0).chunks_exact(VAD_FRAME_SIZE).map(frame_dbfs).collect();
        assert!(others.iter().all(|&db| db > OTHERS_ACTIVE_DBFS));
        assert_eq!(may_echo(&audio_at(&talk(others.len(), 97), -60.0), &others), [false; 3]);
    }

    /// The echo is heard in the first chunk only; then the user's voice covers it.
    fn echo_then_user(others: &[f32]) -> Vec<f32> {
        let mut levels = echo_of(others, 3, 12.0);
        levels[CHUNK_FRAMES..].copy_from_slice(&talk(others.len(), 97)[CHUNK_FRAMES..]);
        audio_at(&levels, -60.0)
    }

    #[test]
    fn an_echo_stays_possible_for_a_while_after_it_was_heard() {
        let others = talk(20 * CHUNK_FRAMES, 11);
        let got = may_echo(&echo_then_user(&others), &others);
        // The chunk it was heard in, and 120 s (15 chunks, less rounding) after it.
        let held = got.iter().take_while(|&&e| e).count();
        assert!((16..=17).contains(&held), "{got:?}");
        assert!(got[held..].iter().all(|&e| !e), "{got:?}");
    }

    #[test]
    fn the_users_monologue_does_not_make_an_echo_forgotten() {
        // The other side is quiet for 144 s, then answers.
        let mut others = talk(20 * CHUNK_FRAMES, 11);
        others[CHUNK_FRAMES..19 * CHUNK_FRAMES].fill(-120.0);
        let got = may_echo(&echo_then_user(&others), &others);
        assert!(got[0] && got[19], "{got:?}");
        assert!(got[1..19].iter().all(|&e| !e), "{got:?}");
    }

    #[test]
    fn nothing_may_echo_while_the_other_side_is_quiet() {
        let mut others = talk(2 * CHUNK_FRAMES, 11);
        let mic = audio_at(&echo_of(&others, 3, 12.0), -60.0);
        others[CHUNK_FRAMES..].fill(-120.0);
        // Even right after an echo.
        assert_eq!(may_echo(&mic, &others), [true, false]);
    }

    #[test]
    fn echo_history_keeps_frame_indices_after_pruning() {
        let mut echo = EchoDetector::default();
        for i in 0..OTHERS_HISTORY_FRAMES + 100 {
            echo.push_others(if i >= OTHERS_HISTORY_FRAMES + 50 { -20.0 } else { -90.0 });
        }
        let end = OTHERS_HISTORY_FRAMES + 100;
        assert!(echo.others_active(end - 50, end));
        assert!(!echo.others_active(end - 150, end - 100));
        // Pruned frames are unknown, not "active".
        assert!(!echo.others_active(0, 10));
        assert!(!echo.follows_others(0, &[-20.0; 10]));
    }

    struct NoObserver;
    impl AudioObserver for NoObserver {}

    #[test]
    fn buffered_audio_prepended_to_live_audio_is_one_recording() {
        // Standby buffered 20 s of both sources (in arrival order), then the
        // live captures go on for 10 s more.
        let mic = tone(30.0, 0.3);
        let sys = tone(30.0, 0.1);
        let frames = |a: &[f32]| a.chunks(VAD_FRAME_SIZE).map(<[f32]>::to_vec).collect::<Vec<_>>();
        let (mic_frames, sys_frames) = (frames(&mic), frames(&sys));
        let split = samples(20.0) / VAD_FRAME_SIZE;
        let (mic_tx, mic_rx) = channel::unbounded();
        let (sys_tx, sys_rx) = channel::unbounded();
        let mut inputs = Inputs::new(mic_frames[split].clone(), mic_rx, sys_rx, true);
        let backlog = (0..split).flat_map(|i| [(Source::Me, mic_frames[i].clone()), (Source::Others, sys_frames[i].clone())]);
        inputs.prepend(backlog);
        for i in split..mic_frames.len() {
            if i > split {
                mic_tx.send(mic_frames[i].clone()).unwrap();
            }
            sys_tx.send(sys_frames[i].clone()).unwrap();
        }
        drop((mic_tx, sys_tx));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.wav");
        let spec = hound::WavSpec { channels: 1, sample_rate: VAD_SAMPLE_RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let writer = WavWriter::create(&path, spec).unwrap();
        let (chunk_tx, chunk_rx) = channel::unbounded();
        audio_loop(inputs, chunk_tx, Some(writer), &NoObserver).unwrap();

        let mixed: Vec<i16> = hound::WavReader::open(&path).unwrap().samples().map(Result::unwrap).collect();
        assert_eq!(mixed.len(), mic.len());
        // Both sources everywhere: no stretch of either was padded with silence.
        let expected = |i: usize| to_i16(mic[i] + sys[i]);
        assert!((0..mixed.len()).step_by(997).all(|i| mixed[i] == expected(i)));
        // Each source is chunked contiguously from 0 s to 30 s.
        let chunks: Vec<Chunk> = chunk_rx.iter().collect();
        for source in [Source::Me, Source::Others] {
            let spans: Vec<_> = chunks.iter().filter(|c| c.source == source).map(|c| (c.start_sec(), c.end_sec())).collect();
            assert_eq!(spans[0].0, 0.0, "{source:?}");
            assert!(spans.windows(2).all(|w| w[0].1 == w[1].0), "{source:?}: {spans:?}");
            assert!((spans.last().unwrap().1 - 30.0).abs() < 0.05, "{source:?}: {spans:?}");
        }
    }

    /// The audio thread + ASR worker with a real engine on a two-track recording:
    /// `ECHO_LIVE_DIR=<dir with me.wav, others.wav (16 kHz mono)> [ECHO_LIVE_MIC=me_echo.wav]
    ///  [ECHO_LIVE_MODEL=<asr model>] \
    ///  cargo test live_end_to_end -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn live_end_to_end() {
        let read_wav = |path: std::path::PathBuf| -> Vec<f32> {
            let mut reader = hound::WavReader::open(&path).unwrap();
            assert_eq!(reader.spec().sample_rate, VAD_SAMPLE_RATE);
            reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect()
        };
        let dir = std::path::PathBuf::from(std::env::var("ECHO_LIVE_DIR").expect("set ECHO_LIVE_DIR"));
        let mic = read_wav(dir.join(std::env::var("ECHO_LIVE_MIC").unwrap_or_else(|_| "me.wav".into())));
        let others = read_wav(dir.join("others.wav"));
        let model = std::env::var("ECHO_LIVE_MODEL")
            .unwrap_or_else(|_| "mlx-community/parakeet-tdt_ctc-0.6b-ja".to_string());

        let hub = std::path::PathBuf::from(std::env::var("HOME").unwrap())
            .join("Library/Caches/io.qluto.echo/huggingface/hub");
        let mut engine = crate::transcription::ASREngine::with_hub(hub);
        engine.set_model(&model).unwrap();

        let first = mic[..VAD_FRAME_SIZE].to_vec();
        let (mic_tx, mic_rx) = channel::bounded(2);
        let (sys_tx, sys_rx) = channel::bounded(2);
        let feeder = std::thread::spawn(move || {
            let mic_frames = mic[VAD_FRAME_SIZE..].chunks_exact(VAD_FRAME_SIZE);
            for (m, o) in mic_frames.zip(others.chunks_exact(VAD_FRAME_SIZE)) {
                mic_tx.send(m.to_vec()).unwrap();
                sys_tx.send(o.to_vec()).unwrap();
            }
        });
        let (chunk_tx, chunk_rx) = channel::unbounded();
        let audio = std::thread::spawn(move || {
            audio_loop(Inputs::for_test(first, mic_rx, sys_rx), chunk_tx, None, &NoObserver).unwrap()
        });
        let engine = std::cell::RefCell::new(engine);
        let mut lines = Vec::new();
        asr_worker(
            chunk_rx,
            |samples| {
                let heard = engine.borrow_mut().has_speech(samples);
                println!("chunk {:4.1}s: VAD {}", samples.len() as f64 / VAD_SAMPLE_RATE as f64, if heard { "speech" } else { "no speech" });
                Ok(heard)
            },
            |samples| {
                let text = engine.borrow_mut().transcribe_samples(samples, Some("ja"), false)?.text;
                println!("  ASR: {text:?}");
                Ok(text)
            },
            |line| lines.push(line),
        );
        feeder.join().unwrap();
        audio.join().unwrap();
        lines.sort_by(|a, b| a.start.total_cmp(&b.start));
        println!();
        for l in &lines {
            println!("[{:5.1}-{:5.1}] {:?}: {}", l.start, l.end, l.source, l.text);
        }
        assert!(!lines.is_empty());
    }

    fn chunk(source: Source, start_sec: f64, end_sec: f64, may_echo: bool) -> Chunk {
        let start = samples(start_sec);
        Chunk {
            source,
            start,
            samples: vec![0.1; samples(end_sec) - start],
            silent: false,
            prominent: true,
            may_echo,
        }
    }

    #[test]
    fn mic_lines_echoing_the_other_side_are_dropped() {
        let (tx, rx) = channel::unbounded();
        // Mic chunks arrive before the system audio covering the same time.
        // Only those that may echo wait for it.
        tx.send(chunk(Source::Me, 0.0, 4.0, true)).unwrap(); // echo
        tx.send(chunk(Source::Me, 4.0, 8.0, true)).unwrap(); // the user, over the other side
        tx.send(chunk(Source::Me, 8.0, 12.0, false)).unwrap(); // the user alone
        tx.send(chunk(Source::Others, 0.0, 8.0, false)).unwrap();
        drop(tx);
        let mut texts = vec![
            "来週の月曜までに見積もりを出して",
            "わかりました、私が担当します",
            "では次の議題に移りましょう",
            "来週の月曜までに見積もりを出してもらえますか",
        ]
        .into_iter();
        let mut lines = Vec::new();
        asr_worker(rx, |_| Ok(true), |_| Ok(texts.next().unwrap().to_string()), |l| lines.push((l.source, l.text)));
        assert_eq!(
            lines,
            vec![
                (Source::Me, "では次の議題に移りましょう".to_string()),
                (Source::Others, "来週の月曜までに見積もりを出してもらえますか".to_string()),
                (Source::Me, "わかりました、私が担当します".to_string()),
            ]
        );
    }

    #[test]
    fn short_lines_the_vad_heard_no_speech_in_are_dropped() {
        let speech = |text: &str, prominent: bool, heard: bool| {
            let mut c = chunk(Source::Me, 0.0, 4.0, false);
            c.prominent = prominent;
            let mut called = false;
            let text = recognize(
                &c,
                &mut |_| Ok(heard),
                &mut |_| {
                    called = true;
                    Ok(text.to_string())
                },
            )
            .unwrap();
            (text, called)
        };
        // Heard: kept whatever its length.
        assert_eq!(speech("はい", true, true), ("はい".to_string(), true));
        assert_eq!(speech("はい", false, true), ("はい".to_string(), true));
        // Not heard and not prominent: not even transcribed.
        assert_eq!(speech("はい", false, false), (String::new(), false));
        // Not heard but prominent: a word or two is noise…
        assert_eq!(speech("キュウリ", true, false), (String::new(), true));
        assert_eq!(speech("フッ。", true, false), (String::new(), true));
        // …a sentence is speech the VAD missed.
        let missed = "後からデータが取れるようになるといいな";
        assert_eq!(speech(missed, true, false), (missed.to_string(), true));
    }
}
