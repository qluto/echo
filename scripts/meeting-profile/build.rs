//! Generates the product code under measurement from ../../src-tauri/src, so the
//! harness runs what the app runs. The only edits: chunk constants, the pause
//! threshold and the echo hold become runtime-tunable (crate::cfg; the defaults
//! are the product's) and a chunk reports when it was cut. Every edit
//! is asserted, so a change in the product source fails the build.
use std::{env, fs, path::PathBuf};

fn swap(src: &mut String, from: &str, to: &str) {
    assert_eq!(src.matches(from).count(), 1, "expected exactly once: {from}");
    *src = src.replace(from, to);
}

/// The item starting at `head` up to the first line that is `end`.
fn item(src: &str, head: &str, end: &str) -> String {
    let i = src.find(head).unwrap_or_else(|| panic!("missing {head}"));
    let j = src[i..].find(end).unwrap() + end.len();
    src[i..i + j].to_string()
}

fn main() {
    let app = PathBuf::from("../../src-tauri/src");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let read = |f: &str| {
        println!("cargo:rerun-if-changed=../../src-tauri/src/{f}");
        fs::read_to_string(app.join(f)).unwrap()
    };
    let no_inner_docs = |s: &str| s.lines().filter(|l| !l.starts_with("//!")).collect::<Vec<_>>().join("\n");

    let mut live = no_inner_docs(&read("live.rs"));
    live.truncate(live.find("#[cfg(test)]\nmod tests").unwrap());
    let live_tests_only = "    #[cfg(test)]\n";
    live = live.replace(live_tests_only, "");
    for (name, default) in [("MIN_CHUNK_SAMPLES", "samples(4.0)"), ("MAX_CHUNK_SAMPLES", "samples(15.0)"), ("PAUSE_FRAMES", "samples(0.5) / VAD_FRAME_SIZE"), ("LONG_PAUSE_FRAMES", "samples(2.0) / VAD_FRAME_SIZE")] {
        swap(&mut live, &format!("const {name}: usize = {default};"), "");
        // Whole names only (PAUSE_FRAMES is also the end of LONG_PAUSE_FRAMES).
        live = live.replace(&format!("LONG_{name}"), "\u{1}").replace(name, &format!("crate::cfg::{}()", name.to_lowercase())).replace('\u{1}', &format!("LONG_{name}"));
    }
    // adapt=0: the pause threshold before it followed the noise floor.
    swap(&mut live, "let threshold = pause_threshold(speech, self.noise_floor());", "let threshold = if crate::cfg::adapt() { pause_threshold(speech, self.noise_floor()) } else { speech - PAUSE_DROP_DB };");
    // hold=1: mic chunks stay whole, and wait for the echo check if the other side is audible in 30% of
    // them, as before the changes; hold=0: none waits.
    swap(&mut live, "{ echo.check(chunk) } else { chunk.split_at_speech() };", "{
            match crate::cfg::hold() { None => echo.check(chunk), Some(hold) => Chunk { may_echo: hold && echo.others_active(&chunk), ..chunk }.split_at_speech() }
        } else { chunk.split_at_speech() };");
    live.push_str("\nimpl EchoDetector { fn others_active(&self, chunk: &Chunk) -> bool {
        let (from, frames) = (chunk.start / VAD_FRAME_SIZE - self.base, chunk.samples.len() / VAD_FRAME_SIZE);
        let to = (from + frames).min(self.others_db.len());
        from < to && self.others_db.range(from..to).filter(|&&db| db > OTHERS_ACTIVE_DBFS).count() as f64 / (to - from) as f64 >= OTHERS_ACTIVE_SHARE
    } }\n");
    // recent=0: a chunk is judged on its own.
    swap(&mut live, "const SPEECH_GOES_ON_SEC: f64 = 15.0;", "");
    live = live.replace("SPEECH_GOES_ON_SEC", "crate::cfg::recent()");
    swap(&mut live, "const SMOOTH_FRAMES: usize = 7;", "");
    live = live.replace("SMOOTH_FRAMES", "crate::cfg::smooth()");
    swap(&mut live, "    may_echo: bool,\n    /// The room's", "    may_echo: bool,\n    /// Stream position (samples) when the cut was made.\n    pub cut_at: usize,\n    /// The room's");
    swap(&mut live, "let rest = self.buf.split_off(at);", "let cut_at = self.start + self.buf.len();\n        let rest = self.buf.split_off(at);");
    swap(&mut live, "prominent, may_echo: false, floor, pause };", "prominent, may_echo: false, floor, pause, cut_at };");
    live.push_str("\nimpl Chunk { pub fn meta(&self) -> (Source, usize, usize, usize, bool, bool, bool) { (self.source, self.start, self.samples.len(), self.cut_at, self.silent, self.prominent, self.may_echo) } }\n");
    fs::write(out.join("live.rs"), live).unwrap();

    let memo = read("memo.rs");
    let mut shim = String::from("use crate::vad::VAD_SAMPLE_RATE;\n");
    for l in memo.lines().filter(|l| l.contains("const LEVEL_DB_") || l.contains("const FLUSH_INTERVAL_SAMPLES")) {
        shim.push_str(l);
        shim.push('\n');
    }
    for f in ["frame_dbfs", "meter_level", "to_i16"] {
        shim.push_str(&item(&memo, &format!("pub(crate) fn {f}("), "\n}\n"));
    }
    fs::write(out.join("memo.rs"), shim).unwrap();

    let partial = read("partial.rs");
    let shim = ["pub(crate) fn quietest_cut(", "pub fn append_text(", "fn is_cjk("].map(|h| item(&partial, h, "\n}\n")).join("\n");
    fs::write(out.join("partial.rs"), shim).unwrap();

    let gate = item(&read("transcription.rs"), "    pub fn has_speech(&mut self", "\n    }\n");
    fs::write(out.join("gate.rs"), format!("#[derive(Default)]\npub struct Gate {{ pub vad: Option<crate::vad::VadProcessor> }}\nimpl Gate {{\n{gate}}}\n")).unwrap();

    // Encoder prototype in half precision: same code, weights and scalars in bf16/f16.
    println!("cargo:rerun-if-changed=../../rust-asr/src/parakeet/encoder.rs");
    println!("cargo:rerun-if-changed=../../rust-asr/src/nn.rs");
    let half = |s: String| s.replace("w.f32(", "crate::proto::half(w, ").replace("Array::from_f32(", "crate::proto::scalar(");
    let enc = no_inner_docs(&fs::read_to_string("../../rust-asr/src/parakeet/encoder.rs").unwrap());
    let mut enc = half(enc).replace("use crate::nn::", "use super::nn_half::").replace("use crate::weights::", "use rust_asr::weights::");
    swap(&mut enc, "Ok(expand_dims(&pe, 0)?)", "Ok(expand_dims(&pe, 0)?.as_dtype(crate::proto::dtype())?)");
    fs::write(out.join("encoder_half.rs"), enc).unwrap();
    let mut nn = half(no_inner_docs(&fs::read_to_string("../../rust-asr/src/nn.rs").unwrap()));
    // The product's hand-written LayerNorm, or MLX's fused kernel.
    swap(&mut nn, "    let last = (x.ndim() - 1) as i32;", "    if crate::proto::fast_norm() { return Ok(mlx_rs::fast::layer_norm(x, w, b, eps)?); }\n    let last = (x.ndim() - 1) as i32;");
    fs::write(out.join("nn_half.rs"), nn).unwrap();
}
