//! Measurement harness for the meeting transcription path (docs/meeting-transcribe-profile.md).
//!
//!   meeting-profile replay <dir> [mic=me.wav] [engine=haas|parakeet|whisper|proto:<spec>]
//!                   [min=4] [max=15] [pause=0.5] [speed=1|0] [seconds=N] [out=run.jsonl]
//!                   [solo=1] [echo=-12 echo_ms=60] [draft=2]
//!                   [snr=10: noise on the mic] [alternate=1: one recording as both sides of a call, in turns]
//!                   before the changes: adapt=0 hold=1 long=99 recent=0 (hold=0: never wait for the echo check)
//!   meeting-profile many < jobs       (one `<dir> key=value…` per line, speed=0; identical chunks are transcribed once)
//!   meeting-profile bench  <wav> [engine=…] [lens=2,4,8,15,30] [seconds=90] [gap=0]
//!   meeting-profile resample
//!
//! replay speed=1 feeds both tracks in real time through the product's
//! audio_loop / asr_worker; speed=0 feeds the same frames as fast as possible
//! (latency is then computed in stream time by analyze.py).
#[macro_use]
extern crate objc;

#[path = "../../../src-tauri/src/audio_capture.rs"]
mod audio_capture;
#[path = "../../../src-tauri/src/system_audio.rs"]
mod system_audio;
#[path = "../../../src-tauri/src/vad.rs"]
mod vad;
mod gate { include!(concat!(env!("OUT_DIR"), "/gate.rs")); }
mod live { include!(concat!(env!("OUT_DIR"), "/live.rs")); }
mod memo { include!(concat!(env!("OUT_DIR"), "/memo.rs")); }
mod partial { include!(concat!(env!("OUT_DIR"), "/partial.rs")); }
mod proto;

/// The product's chunk constants, tunable (build.rs points live.rs here).
mod cfg {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static MIN: AtomicUsize = AtomicUsize::new(crate::live::samples(4.0));
    static MAX: AtomicUsize = AtomicUsize::new(crate::live::samples(15.0));
    static PAUSE: AtomicUsize = AtomicUsize::new(crate::live::samples(0.5) / 512);
    pub fn min_chunk_samples() -> usize { MIN.load(Relaxed) }
    pub fn max_chunk_samples() -> usize { MAX.load(Relaxed) }
    pub fn pause_frames() -> usize { PAUSE.load(Relaxed) }
    static ADAPT: AtomicUsize = AtomicUsize::new(1);
    /// 0 never, 1 whole chunks the other side is audible in, 2 the product's EchoDetector.
    static HOLD: AtomicUsize = AtomicUsize::new(2);
    /// Frames; "never" is longer than any chunk.
    static LONG_PAUSE: AtomicUsize = AtomicUsize::new(crate::live::samples(2.0) / 512);
    static RECENT: AtomicUsize = AtomicUsize::new(15);
    pub fn recent() -> f64 { let s = RECENT.load(Relaxed) as f64; if s == 0.0 { f64::NEG_INFINITY } else { s } }
    pub fn set_recent(sec: f64) { RECENT.store(sec as usize, Relaxed); }
    static SMOOTH: AtomicUsize = AtomicUsize::new(7);
    pub fn smooth() -> usize { SMOOTH.load(Relaxed) }
    pub fn set_smooth(frames: f64) { SMOOTH.store(frames as usize, Relaxed); }
    pub fn long_pause_frames() -> usize { LONG_PAUSE.load(Relaxed) }
    pub fn set_long_pause(sec: f64) { LONG_PAUSE.store(crate::live::samples(sec) / 512, Relaxed); }
    pub fn adapt() -> bool { ADAPT.load(Relaxed) == 1 }
    pub fn hold() -> Option<bool> { match HOLD.load(Relaxed) { 0 => Some(false), 1 => Some(true), _ => None } }
    pub fn set_changes(adapt: f64, hold: f64) { ADAPT.store(adapt as usize, Relaxed); HOLD.store(hold as usize, Relaxed); }
    pub fn set(min: f64, max: f64, pause: f64) {
        MIN.store(crate::live::samples(min), Relaxed);
        MAX.store(crate::live::samples(max), Relaxed);
        PAUSE.store(crate::live::samples(pause) / 512, Relaxed);
    }
}

pub struct AudioDevice { pub name: String, pub is_default: bool }

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use crossbeam_channel as channel;
use live::{AudioObserver, Chunk, Source};
use serde_json::json;

const SR: f64 = 16000.0;
/// Same cap as `ASREngine::start`.
const MLX_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;

enum Engine { Haas(rust_asr::HaasEngine), Parakeet(rust_asr::ParakeetEngine), Whisper(rust_asr::WhisperEngine), Proto(proto::Proto) }

impl Engine {
    fn load(name: &str) -> Result<Self> {
        rust_asr::set_cache_limit(MLX_CACHE_LIMIT_BYTES);
        let hub = PathBuf::from(std::env::var("HOME")?).join("Library/Caches/io.qluto.echo/huggingface/hub");
        // Never download: this harness must not touch Echo's cache.
        std::env::set_var("HF_HUB_OFFLINE", "1");
        Ok(match name {
            "haas" => { let e = rust_asr::HaasEngine::load(&hub, rust_asr::haas::HAAS_MODEL_ID)?; e.warmup()?; Self::Haas(e) }
            "parakeet" => { let e = rust_asr::ParakeetEngine::load(&hub, rust_asr::parakeet::PARAKEET_MODEL_ID)?; e.warmup()?; Self::Parakeet(e) }
            "whisper" => { let e = rust_asr::WhisperEngine::load(&hub, "mlx-community/whisper-large-v3-turbo")?; e.warmup()?; Self::Whisper(e) }
            other => {
                let spec = other.strip_prefix("proto:").ok_or_else(|| anyhow!("engine {other}"))?;
                let e = proto::Proto::load(&hub, spec)?;
                e.run(&vec![0.0; 8000])?;
                Self::Proto(e)
            }
        })
    }
    fn run(&self, s: &[f32]) -> Result<(String, Option<proto::Stages>)> {
        Ok(match self {
            Self::Haas(e) => (e.transcribe_samples(s, "ja")?.text, None),
            Self::Parakeet(e) => (e.transcribe_samples(s, "ja")?.text, None),
            Self::Whisper(e) => (e.transcribe_samples(s, "ja")?.text, None),
            Self::Proto(e) => { let (t, st) = e.run(s)?; (t, Some(st)) }
        })
    }
}

fn epoch() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() }

/// (CPU seconds, CPU energy J, footprint MB) of this process so far.
fn usage() -> (f64, f64, f64) {
    // struct rusage_info_v6: uuid[16] then u64s (see <sys/resource.h>).
    extern "C" { fn proc_pid_rusage(pid: i32, flavor: i32, buf: *mut u64) -> i32; fn mach_timebase_info(i: *mut [u32; 2]) -> i32; }
    let (mut b, mut tb) = ([0u64; 64], [0u32; 2]);
    unsafe { proc_pid_rusage(std::process::id() as i32, 6, b.as_mut_ptr()); mach_timebase_info(&mut tb); }
    let f = |i: usize| b[2 + i]; // fields after the uuid
    let tick = tb[0] as f64 / tb[1] as f64 / 1e9;
    // 0 user, 1 system, 7 phys_footprint
    ((f(0) + f(1)) as f64 * tick, f(ENERGY_NJ) as f64 / 1e9, f(7) as f64 / 1048576.0)
}
/// Index of ri_energy_nj among the u64s after ri_uuid (offsetof in <sys/resource.h>).
const ENERGY_NJ: usize = 40;

fn thread_cpu() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 + t.tv_nsec as f64 / 1e9
}

fn read_wav(p: &Path) -> Vec<f32> {
    let mut r = hound::WavReader::open(p).unwrap_or_else(|e| panic!("{p:?}: {e}"));
    assert_eq!((r.spec().sample_rate, r.spec().channels), (16000, 1));
    r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect()
}

/// 90th percentile frame level, dBFS.
fn speech_level(x: &[f32]) -> f32 {
    let mut db: Vec<f32> = x.chunks_exact(512).map(memo::frame_dbfs).collect();
    db.sort_by(f32::total_cmp);
    db[db.len() * 9 / 10]
}

/// Adds pink noise at `db` dBFS (always the same).
fn add_noise(x: &mut [f32], db: f32) {
    let (mut r, mut b) = (0x2545_f491u32, [0.0f32; 3]);
    let noise: Vec<f32> = x.iter().map(|_| {
        r ^= r << 13; r ^= r >> 17; r ^= r << 5;
        let w = r as f32 / u32::MAX as f32 * 2.0 - 1.0;
        b[0] = 0.99765 * b[0] + w * 0.0990460; // Kellet's pink filter
        b[1] = 0.96300 * b[1] + w * 0.2965164;
        b[2] = 0.57000 * b[2] + w * 1.0526913;
        b[0] + b[1] + b[2] + w * 0.1848
    }).collect();
    let rms = (noise.iter().map(|v| v * v).sum::<f32>() / noise.len() as f32).sqrt();
    let gain = 10f32.powf(db / 20.0) / rms;
    x.iter_mut().zip(noise).for_each(|(s, n)| *s += n * gain);
}

/// A one-track recording as a two-sided call: its stretches between pauses of
/// 0.5 s go to either side in turn (at least 3 s each).
fn take_turns(x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (mut me, mut others) = (vec![0.0; x.len()], vec![0.0; x.len()]);
    let pause = speech_level(x) - 18.0;
    let (mut quiet, mut from, mut mine) = (0, 0, true);
    for (i, f) in x.chunks_exact(512).enumerate() {
        quiet = if memo::frame_dbfs(f) < pause { quiet + 1 } else { 0 };
        let at = (i + 1) * 512;
        if quiet == 16 && at - from > 3 * 16000 || at + 512 > x.len() {
            let to = if at + 512 > x.len() { x.len() } else { at - 8 * 512 };
            (if mine { &mut me } else { &mut others })[from..to].copy_from_slice(&x[from..to]);
            (from, mine) = (to, !mine);
        }
    }
    (me, others)
}

struct NoObserver;
impl AudioObserver for NoObserver {}

/// Results by engine and exact samples, for `many`: most chunks are the same from one configuration to the next.
type Cache = HashMap<(String, u64), (String, f64)>;

fn hash(s: &[f32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.iter().for_each(|x| x.to_bits().hash(&mut h));
    h.finish()
}

fn replay(dir: &Path, o: &HashMap<String, String>, engine: &Engine, mut cache: Option<&mut Cache>) -> Result<()> {
    let get = |k: &str, d: &str| o.get(k).cloned().unwrap_or_else(|| d.into());
    let num = |k: &str, d: f64| o.get(k).map_or(d, |v| v.parse().unwrap());
    cfg::set(num("min", 4.0), num("max", 15.0), num("pause", 0.5));
    cfg::set_changes(num("adapt", 1.0), num("hold", 2.0));
    cfg::set_long_pause(num("long", 2.0));
    cfg::set_recent(num("recent", 15.0));
    cfg::set_smooth(num("smooth", 7.0));
    let speed = num("speed", 1.0);
    let draft = (num("draft", 0.0) * SR) as usize;
    let mut mic = read_wav(&dir.join(get("mic", "me.wav")));
    let mut others = if o.contains_key("solo") { vec![0.0; mic.len()] } else { read_wav(&dir.join("others.wav")) };
    let n = ((num("seconds", 1e9) * SR) as usize).min(mic.len()).min(others.len());
    mic.truncate(n);
    others.truncate(n);
    let own_level = speech_level(&mic) - 18.0;
    if o.contains_key("alternate") {
        (mic, others) = take_turns(&mic);
    }
    // Where the user talks, before noise and echo are added.
    let own: Vec<bool> = mic.chunks_exact(512).map(|f| memo::frame_dbfs(f) > own_level).collect();
    if o.contains_key("alternate") {
        add_noise(&mut mic, -58.0);
    }
    if o.contains_key("snr") {
        let level = speech_level(&mic) - num("snr", 0.0) as f32;
        add_noise(&mut mic, level);
    }
    if o.contains_key("echo") {
        // The other side out of the speakers and into the mic, `echo` dB from its level.
        let (gain, delay) = (10f32.powf(num("echo", 0.0) as f32 / 20.0), (num("echo_ms", 60.0) / 1e3 * SR) as usize);
        for i in delay..n { mic[i] += others[i - delay] * gain; }
    }

    let mut gate = gate::Gate::default();
    gate.has_speech(&vec![0.0; 1024]);
    let mut out: Box<dyn Write> = match o.get("out") { Some(p) => Box::new(std::fs::File::create(p)?), None => Box::new(std::io::stdout()) };

    let frames: Vec<(Vec<f32>, Vec<f32>)> = mic.chunks_exact(512).zip(others.chunks_exact(512)).map(|(a, b)| (a.to_vec(), b.to_vec())).collect();
    let wav = std::env::temp_dir().join(format!("meeting-profile-{}.wav", std::process::id()));
    let spec = hound::WavSpec { channels: 1, sample_rate: 16000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let writer = hound::WavWriter::create(&wav, spec)?;

    let (chunk_tx, chunk_rx) = channel::unbounded::<Chunk>();
    let (u0, t0, w0) = (usage(), Instant::now(), epoch());
    let inputs = if speed == 0.0 {
        live::Inputs::from_frames(frames.into_iter().flat_map(|(m, s)| [(Source::Me, m), (Source::Others, s)]))
    } else {
        let (mic_tx, mic_rx) = channel::bounded(256);
        let (sys_tx, sys_rx) = channel::bounded(256);
        let first = frames[0].0.clone();
        std::thread::spawn(move || {
            for (i, (m, s)) in frames.into_iter().enumerate() {
                // Frame i has been captured once its last sample has been.
                let due = Duration::from_secs_f64((i + 1) as f64 * 512.0 / SR / speed);
                std::thread::sleep(due.saturating_sub(t0.elapsed()));
                if i > 0 { let _ = mic_tx.send(m); }
                let _ = sys_tx.send(s);
            }
        });
        live::Inputs::for_test(first, mic_rx, sys_rx)
    };
    let audio = std::thread::Builder::new().name("audio".into()).spawn(move || {
        let c = thread_cpu();
        live::audio_loop(inputs, chunk_tx, Some(writer), &NoObserver).unwrap();
        thread_cpu() - c
    })?;

    // One record per chunk, filled in by the worker's callbacks.
    let recs = RefCell::new(Vec::<serde_json::Value>::new());
    let lines = RefCell::new(Vec::<serde_json::Value>::new());
    let queued = Cell::new(0usize);
    let asr_c0 = thread_cpu();
    let chunks = std::iter::from_fn(|| {
        let c = chunk_rx.recv().ok()?;
        queued.set(chunk_rx.len());
        let (src, start, len, cut_at, silent, prominent, may_echo) = c.meta();
        let id = recs.borrow().len();
        recs.borrow_mut().push(json!({
            "chunk": id, "source": src, "start": start as f64 / SR, "len": len as f64 / SR,
            "cut": cut_at as f64 / SR, "got": t0.elapsed().as_secs_f64(), "silent": silent, "prominent": prominent,
            "may_echo": may_echo, "queued": queued.get(),
            "own": if src == Source::Me { own[(start / 512).min(own.len())..((start + len) / 512).min(own.len())].iter().filter(|&&t| t).count() as f64 * 512.0 / SR } else { 0.0 },
        }));
        Some(c)
    });
    live::asr_worker(
        chunks,
        |s| {
            let t = Instant::now();
            let heard = gate.has_speech(s);
            let mut r = recs.borrow_mut();
            let r = r.last_mut().unwrap();
            r["vad_ms"] = json!(t.elapsed().as_secs_f64() * 1e3);
            r["heard"] = json!(heard);
            Ok(heard)
        },
        |s| {
            if draft > 0 {
                // Prototype cost of live drafts: re-decode the open chunk every `draft` seconds.
                let t = Instant::now();
                let mut n = 0;
                for end in (draft..s.len()).step_by(draft) { engine.run(&s[..end])?; n += 1; }
                let mut r = recs.borrow_mut();
                let r = r.last_mut().unwrap();
                r["draft_ms"] = json!(t.elapsed().as_secs_f64() * 1e3);
                r["drafts"] = json!(n);
            }
            let key = cache.as_ref().map(|_| (get("engine", "haas"), hash(s)));
            let (t, c) = (Instant::now(), thread_cpu());
            let known = key.as_ref().and_then(|k| cache.as_ref()?.get(k).cloned());
            let (text, st, ms) = match known {
                Some((text, ms)) => (text, None, ms),
                None => { let (text, st) = engine.run(s)?; (text, st, t.elapsed().as_secs_f64() * 1e3) }
            };
            if let (Some(cache), Some(k)) = (cache.as_mut(), key) { cache.insert(k, (text.clone(), ms)); }
            let mut r = recs.borrow_mut();
            let r = r.last_mut().unwrap();
            r["asr_ms"] = json!(ms);
            r["asr_cpu_ms"] = json!((thread_cpu() - c) * 1e3);
            r["chars"] = json!(text.chars().count());
            if let Some(st) = st { r["enc_ms"] = json!(st.enc * 1e3); r["dec_ms"] = json!(st.dec * 1e3); }
            Ok(text)
        },
        |l| lines.borrow_mut().push(json!({
            "line": l.text, "source": l.source, "start": l.start, "end": l.end,
            "after_chunk": recs.borrow().len() - 1, "shown": t0.elapsed().as_secs_f64(),
        })),
    );
    let asr_cpu = thread_cpu() - asr_c0;
    let audio_cpu = audio.join().unwrap();
    let (u1, wall) = (usage(), t0.elapsed().as_secs_f64());
    let _ = std::fs::remove_file(&wav);
    for r in recs.borrow().iter().chain(lines.borrow().iter()) { writeln!(out, "{r}")?; }
    let (active, cache) = rust_asr::mlx_memory();
    let summary = json!({
        "summary": true, "opts": o, "audio_s": n as f64 / SR, "wall_s": wall, "t0": w0, "t1": epoch(),
        "cpu_s": u1.0 - u0.0, "cpu_j": u1.1 - u0.1, "audio_thread_cpu_s": audio_cpu, "asr_thread_cpu_s": asr_cpu,
        "footprint_mb": u1.2, "mlx_active_mb": active / 1048576, "mlx_cache_mb": cache / 1048576,
    });
    writeln!(out, "{summary}")?;
    eprintln!("{summary}");
    Ok(())
}

/// Fixed-length chunks of `wav`, back to back or `gap` seconds apart: time and
/// marks (epoch) per length, for lining up with sampler.c's CSV.
fn bench(wav: &Path, o: &HashMap<String, String>) -> Result<()> {
    let get = |k: &str, d: &str| o.get(k).cloned().unwrap_or_else(|| d.into());
    let secs: f64 = get("seconds", "90").parse()?;
    let gap: f64 = get("gap", "0").parse()?;
    let audio = read_wav(wav);
    let engine = Engine::load(&get("engine", "haas"))?;
    for len in get("lens", "2,4,8,15,30").split(',').map(|v| v.parse::<f64>().unwrap()) {
        let n = (len * SR) as usize;
        let total = ((secs * SR) as usize).min(audio.len());
        let chunks: Vec<&[f32]> = audio[..total].chunks_exact(n).collect();
        for c in chunks.iter().take(2) { engine.run(c)?; } // shapes seen once
        std::thread::sleep(Duration::from_secs_f64(1.0));
        let (u0, t0, w0) = (usage(), Instant::now(), epoch());
        let mut ms = Vec::new();
        let mut st = [0.0f64; 4];
        for c in &chunks {
            let t = Instant::now();
            let (_, s) = engine.run(c)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if let Some(s) = s { st[0] += s.mel; st[1] += s.enc; st[2] += s.dec; st[3] += s.syncs as f64; }
            if gap > 0.0 { std::thread::sleep(Duration::from_secs_f64(gap)); }
        }
        let (u1, w1) = (usage(), epoch());
        let audio_s = chunks.len() as f64 * len;
        ms.sort_by(f64::total_cmp);
        println!("{}", json!({
            "engine": get("engine", "haas"), "len": len, "n": chunks.len(), "gap": gap, "audio_s": audio_s, "t0": w0, "t1": w1,
            "median_ms": ms[ms.len() / 2], "p90_ms": ms[ms.len() * 9 / 10], "busy_ms_per_audio_s": ms.iter().sum::<f64>() / audio_s,
            "cpu_ms_per_audio_s": (u1.0 - u0.0) * 1e3 / audio_s, "cpu_mj_per_audio_s": (u1.1 - u0.1) * 1e3 / audio_s,
            "mel_ms": st[0] * 1e3 / chunks.len() as f64, "enc_ms": st[1] * 1e3 / chunks.len() as f64, "dec_ms": st[2] * 1e3 / chunks.len() as f64,
            "syncs": st[3] / chunks.len() as f64, "wall": t0.elapsed().as_secs_f64(),
        }));
        std::thread::sleep(Duration::from_secs_f64(1.0));
    }
    Ok(())
}

/// CPU cost of the capture callback's 48 kHz → 16 kHz conversion (product `FrameAccumulator`), per source.
fn resample() -> Result<()> {
    for (rate, ch) in [(48000u32, 1usize), (48000, 2), (44100, 1)] {
        let (tx, rx) = channel::unbounded();
        let mut acc = audio_capture::FrameAccumulator::new(rate, ch, tx)?;
        let secs = 60;
        let buf: Vec<f32> = (0..rate as usize / 100 * ch).map(|i| (i as f32 * 0.05).sin() * 0.1).collect();
        let c = thread_cpu();
        for _ in 0..secs * 100 { acc.push_samples(&buf); }
        let cpu = thread_cpu() - c;
        println!("{rate} Hz {ch}ch: {:.2} ms CPU per second of audio ({} frames)", cpu * 1e3 / secs as f64, rx.len());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let opts = |from: usize| -> HashMap<String, String> { args.iter().skip(from).filter_map(|a| a.split_once('=')).map(|(k, v)| (k.into(), v.into())).collect() };
    match args.get(1).map(String::as_str) {
        Some("replay") => { let o = opts(3); replay(Path::new(&args[2]), &o, &Engine::load(o.get("engine").map_or("haas", |e| e))?, None) }
        // Replays listed one per line (`<dir> [key=value]…`) on stdin, in one process.
        Some("many") => {
            let (mut engines, mut cache) = (HashMap::<String, Engine>::new(), Cache::new());
            for line in std::io::stdin().lines() {
                let line = line?;
                let mut words = line.split_whitespace();
                let Some(dir) = words.next() else { continue };
                let o: HashMap<String, String> = words.filter_map(|a| a.split_once('=')).map(|(k, v)| (k.into(), v.into())).collect();
                let name = o.get("engine").cloned().unwrap_or("haas".into());
                if !engines.contains_key(&name) { engines.insert(name.clone(), Engine::load(&name)?); }
                replay(Path::new(dir), &o, &engines[&name], Some(&mut cache))?;
            }
            Ok(())
        }
        Some("bench") => bench(Path::new(&args[2]), &opts(3)),
        Some("resample") => resample(),
        _ => Err(anyhow!("usage: meeting-profile replay|bench|resample …")),
    }
}
