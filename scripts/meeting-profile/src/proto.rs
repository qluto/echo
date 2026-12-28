//! Haas-ja assembled from rust-asr's public parts, so each stage can be timed,
//! plus prototypes of cheaper variants (not product code):
//! - decode: `product` (two GPU syncs per step), `one` (both argmaxes in one
//!   sync), `block` (joint over the next 16 frames at once: one sync per token), `cpu`/`cpublock` (the same on MLX's CPU stream)
//! - encoder: f32 (product), bf16, f16; optionally MLX's fused LayerNorm
use std::cell::Cell;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Result};
use mlx_rs::ops::indexing::{argmax_axis, IndexOp};
use mlx_rs::transforms::eval;
use mlx_rs::{Array, Dtype};
use rust_asr::haas::{audio, kda::PredictionNetwork, spm::SentencePiece};
use rust_asr::nn::linear;
use rust_asr::weights::Weights;

thread_local! {
    static DTYPE: Cell<Dtype> = const { Cell::new(Dtype::Float32) };
    static FAST_NORM: Cell<bool> = const { Cell::new(false) };
}
pub fn dtype() -> Dtype { DTYPE.get() }
pub fn fast_norm() -> bool { FAST_NORM.get() }
pub fn half(w: &Weights, key: &str) -> Result<Array> { Ok(w.f32(key)?.as_dtype(dtype())?) }
pub fn scalar(v: f32) -> Array { Array::from_f32(v).as_dtype(dtype()).unwrap() }

mod nn_half { include!(concat!(env!("OUT_DIR"), "/nn_half.rs")); }
mod encoder_half { include!(concat!(env!("OUT_DIR"), "/encoder_half.rs")); }

const VOCAB: i32 = 3072;
const BLANK: i32 = VOCAB;
const BLOCK: i32 = 16;

#[derive(Default, Clone, Copy, Debug)]
pub struct Stages { pub mel: f64, pub enc: f64, pub dec: f64, pub syncs: usize, pub tokens: usize }

struct Dec {
    embed: Array, pn: PredictionNetwork,
    ew: Array, eb: Array, pw: Array, pb: Array, ow: Array, ob: Array,
}

pub struct Proto {
    enc: encoder_half::Encoder, dec: Dec, product_dec: rust_asr::haas::decoder::Decoder,
    tok: SentencePiece, fb: Array, window: Array, dtype: Dtype, mode: String, fast: bool,
}

impl Proto {
    /// `spec`: `<f32|bf16|f16>[+norm],<product|one|block|cpu>`
    pub fn load(hub: &Path, spec: &str) -> Result<Self> {
        let (enc_spec, mode) = spec.split_once(',').ok_or_else(|| anyhow!("proto spec {spec}"))?;
        let fast = enc_spec.ends_with("+norm");
        let dt = match enc_spec.trim_end_matches("+norm") { "f32" => Dtype::Float32, "bf16" => Dtype::Bfloat16, "f16" => Dtype::Float16, o => return Err(anyhow!("dtype {o}")) };
        let dir = hub.join("models--mrjnzzz--Haas-ja-v1.0-mlx/snapshots").join(rust_asr::haas::HAAS_REVISION);
        let w = Weights::load(dir.join("model.safetensors").to_str().unwrap())?;
        DTYPE.set(dt);
        FAST_NORM.set(fast);
        Ok(Self {
            enc: encoder_half::Encoder::load(&w)?,
            product_dec: rust_asr::haas::decoder::Decoder::load(&w)?,
            dec: Dec {
                embed: w.f32("embed.weight")?, pn: PredictionNetwork::load(&w)?,
                ew: w.f32("joint_enc.weight")?, eb: w.f32("joint_enc.bias")?,
                pw: w.f32("joint_pred.weight")?, pb: w.f32("joint_pred.bias")?,
                ow: w.f32("joint_out.weight")?, ob: w.f32("joint_out.bias")?,
            },
            tok: SentencePiece::load(&dir.join("tokenizer.model"))?,
            fb: w.f32("fb")?, window: audio::padded_window(&w.f32("window")?)?,
            dtype: dt, mode: mode.to_string(), fast,
        })
    }

    pub fn run(&self, samples: &[f32]) -> Result<(String, Stages)> {
        DTYPE.set(self.dtype);
        FAST_NORM.set(self.fast);
        let mut s = Stages::default();
        let t = Instant::now();
        let (mel, valid) = audio::extract_features(&Array::from_slice(samples, &[samples.len() as i32]), &self.fb, &self.window)?;
        let mel = mel.as_dtype(self.dtype)?;
        mel.eval()?;
        s.mel = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let enc = self.enc.forward_valid(&mel, Some(valid))?.as_dtype(Dtype::Float32)?;
        enc.eval()?;
        s.enc = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let tokens = match self.mode.as_str() {
            "product" => self.product_dec.decode(&enc)?,
            "cpu" => on_cpu(|| self.decode(&enc, 1, &mut s.syncs))?,
            "cpublock" => on_cpu(|| self.decode(&enc, 8, &mut s.syncs))?,
            "one" => self.decode(&enc, 1, &mut s.syncs)?,
            _ => self.decode(&enc, BLOCK, &mut s.syncs)?,
        };
        s.dec = t.elapsed().as_secs_f64();
        s.tokens = tokens.len();
        Ok((self.tok.decode(&tokens).trim().to_string(), s))
    }

    /// The product's greedy TDT loop, with the joint evaluated for `block` frames per sync.
    fn decode(&self, enc: &Array, block: i32, syncs: &mut usize) -> Result<Vec<i32>> {
        let d = &self.dec;
        let total = enc.shape()[1];
        let ep = linear(enc, &d.ew, Some(&d.eb))?.reshape(&[total, 640])?;
        ep.eval()?;
        let predict = |tok: i32, st: &_| -> Result<_> {
            let y = d.embed.index((tok, ..)).reshape(&[1, 640])?;
            let (g, next) = d.pn.step(&y, st)?;
            Ok((linear(&g, &d.pw, Some(&d.pb))?, next))
        };
        let mut state = d.pn.empty_state()?;
        let (mut pred, mut next_state) = predict(BLANK, &state)?;
        let (mut out, mut t, mut last_t, mut on_last) = (Vec::new(), 0i32, -1i32, 0i32);
        // Argmaxes of the joint for frames `base..`, valid for the current `pred`.
        let (mut base, mut toks, mut durs): (i32, Vec<u32>, Vec<u32>) = (0, vec![], vec![]);
        while t < total {
            if toks.is_empty() || t - base >= toks.len() as i32 {
                let hi = (t + block).min(total);
                let h = mlx_rs::nn::relu(&(&ep.index((t..hi, ..)) + &pred))?;
                let l = linear(&h, &d.ow, Some(&d.ob))?;
                let a = argmax_axis(&l.index((.., 0..(BLANK + 1))), -1, false)?;
                let b = argmax_axis(&l.index((.., (BLANK + 1)..)), -1, false)?;
                eval([&a, &b])?;
                *syncs += 1;
                (base, toks, durs) = (t, a.as_slice::<u32>().to_vec(), b.as_slice::<u32>().to_vec());
            }
            let i = (t - base) as usize;
            let (token, skip) = (toks[i] as i32, durs[i] as i32);
            if token == BLANK {
                t += skip.max(1);
                continue;
            }
            out.push(token);
            on_last = if t == last_t { on_last + 1 } else { 1 };
            last_t = t;
            state = next_state;
            (pred, next_state) = predict(token, &state)?;
            toks.clear();
            t += skip;
            if on_last >= 10 && t == last_t {
                t += 1;
            }
        }
        Ok(out)
    }
}

fn on_cpu<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    mlx_rs::with_stream(&mlx_rs::Stream::cpu(), f)
}
