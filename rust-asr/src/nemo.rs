//! NeMo checkpoints (`.nemo`) converted into the safetensors layout the MLX
//! engines read.
//!
//! DeNA's dialogue fine-tunes of Parakeet-ja and Haas-ja are published only as
//! `.nemo` files: a tar holding `model_config.yaml`, the SentencePiece
//! tokenizer and `model_weights.ckpt`, a PyTorch zip (stored, not compressed)
//! whose `data.pkl` names each tensor and points at its raw storage. This
//! module reads that without Python or PyTorch: a tar walk, a zip central
//! directory, and the handful of pickle opcodes `torch.save` emits for a
//! state dict. [`convert`] then renames and transposes every tensor into the
//! names the MLX conversions use (`mlx-community/parakeet-tdt_ctc-0.6b-ja`,
//! `mrjnzzz/Haas-ja-v1.0-mlx`), so the existing loaders read the result as is,
//! and streams it into a safetensors file one tensor at a time.
//!
//! A model is downloaded and converted once, on first load; the `.nemo` is
//! deleted afterwards, so the cache holds only the converted weights.

use anyhow::{anyhow, bail, Context, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Which engine's weight layout a checkpoint converts to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// FastConformer + LSTM TDT decoder (`parakeet/`).
    Parakeet,
    /// FastConformer + KDA TDT decoder (`haas/`).
    Haas,
}

/// A `.nemo` model on the Hub, pinned to a commit so a later push never
/// changes what Echo converts.
pub struct NemoModel {
    pub id: &'static str,
    /// hf-hub's cache dir name for `id`.
    pub cache_repo: &'static str,
    pub revision: &'static str,
    pub file: &'static str,
    pub layout: Layout,
}

/// DeNA's Parakeet-ja fine-tuned on conversational speech (CC-BY-4.0).
pub const PARAKEET_JA_DIALOGUE: NemoModel = NemoModel {
    id: "dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue",
    cache_repo: "models--dena-ai--parakeet-tdt_ctc-0.6b-ja-dialogue",
    revision: "839ce2508439c6865394a18f0e0899eec925fe3d",
    file: "parakeet-tdt_ctc-0.6b-ja-dialogue.nemo",
    layout: Layout::Parakeet,
};

/// DeNA's Haas-ja-v1.0 fine-tuned on conversational speech (Apache-2.0).
pub const HAAS_JA_DIALOGUE: NemoModel = NemoModel {
    id: "dena-ai/Haas-ja-v1.0-dialogue",
    cache_repo: "models--dena-ai--Haas-ja-v1.0-dialogue",
    revision: "8722f3f855b2d6a1327d46c2d8d3dfaa842b5890",
    file: "Haas-ja-v1.0-dialogue.nemo",
    layout: Layout::Haas,
};

const MODELS: [&NemoModel; 2] = [&PARAKEET_JA_DIALOGUE, &HAAS_JA_DIALOGUE];

/// The `.nemo` model with this id, if it is one.
pub fn model(id: &str) -> Option<&'static NemoModel> {
    MODELS
        .iter()
        .copied()
        .find(|m| m.id.eq_ignore_ascii_case(id))
}

/// Files of a converted model.
pub struct Converted {
    pub safetensors: PathBuf,
    /// SentencePiece model.
    pub tokenizer_model: PathBuf,
    /// SentencePiece vocab (`piece\tscore` per line, in id order).
    pub tokenizer_vocab: PathBuf,
}

impl NemoModel {
    /// Where the converted files live: the hf-hub snapshot dir of the pinned
    /// revision, so the app's cache checks and model deletion see them.
    pub fn snapshot_dir(&self, hub_cache_dir: &Path) -> PathBuf {
        hub_cache_dir
            .join(self.cache_repo)
            .join("snapshots")
            .join(self.revision)
    }

    fn converted(&self, hub_cache_dir: &Path) -> Converted {
        let dir = self.snapshot_dir(hub_cache_dir);
        Converted {
            safetensors: dir.join("model.safetensors"),
            tokenizer_model: dir.join("tokenizer.model"),
            tokenizer_vocab: dir.join("tokenizer.vocab"),
        }
    }

    /// Whether the model is downloaded and converted.
    pub fn is_converted(&self, hub_cache_dir: &Path) -> bool {
        let out = self.converted(hub_cache_dir);
        out.safetensors.is_file() && out.tokenizer_model.is_file() && out.tokenizer_vocab.is_file()
    }

    /// The converted model, downloading and converting it first if needed.
    pub fn ensure(&self, hub_cache_dir: &Path) -> Result<Converted> {
        let out = self.converted(hub_cache_dir);
        if self.is_converted(hub_cache_dir) {
            return Ok(out);
        }
        use hf_hub::api::sync::ApiBuilder;
        use hf_hub::{Repo, RepoType};
        let api = ApiBuilder::new()
            .with_cache_dir(hub_cache_dir.to_path_buf())
            .with_progress(false)
            .build()
            .map_err(|e| anyhow!("hf-hub init: {e}"))?;
        let repo = api.repo(Repo::with_revision(
            self.id.to_string(),
            RepoType::Model,
            self.revision.to_string(),
        ));
        log::info!("Downloading {} ({})", self.id, self.file);
        let nemo = repo
            .get(self.file)
            .map_err(|e| anyhow!("fetch {}: {e}", self.file))?;
        log::info!("Converting {} for MLX", self.id);
        let t = std::time::Instant::now();
        convert(&nemo, self.layout, &out)?;
        log::info!("Converted {} in {:.1?}", self.id, t.elapsed());
        // The snapshot entry is a symlink into blobs/: drop both, so the
        // 2.5 GB checkpoint is not kept next to its conversion.
        if let Ok(blob) = fs::canonicalize(&nemo) {
            let _ = fs::remove_file(blob);
        }
        let _ = fs::remove_file(&nemo);
        Ok(out)
    }
}

/// Convert the `.nemo` at `nemo` into `out`'s files. Each is written to a
/// temporary name and renamed, so an interrupted conversion is redone.
pub fn convert(nemo: &Path, layout: Layout, out: &Converted) -> Result<()> {
    let mut file = File::open(nemo).with_context(|| format!("open {}", nemo.display()))?;
    let members = tar_members(&mut file)?;
    let member = |suffix: &str| {
        members
            .iter()
            .find(|(name, _, _)| name.ends_with(suffix))
            .map(|&(_, off, len)| (off, len))
            .ok_or_else(|| anyhow!("{suffix} not found in {}", nemo.display()))
    };
    if let Some(dir) = out.safetensors.parent() {
        fs::create_dir_all(dir)?;
    }
    for (suffix, dest) in [
        ("tokenizer.model", &out.tokenizer_model),
        ("tokenizer.vocab", &out.tokenizer_vocab),
    ] {
        let (off, len) = member(suffix)?;
        let mut bytes = vec![0u8; len as usize];
        file.seek(SeekFrom::Start(off))?;
        file.read_exact(&mut bytes)?;
        write_atomically(dest, |w| Ok(w.write_all(&bytes)?))?;
    }

    let (ckpt_off, ckpt_len) = member("model_weights.ckpt")?;
    let ckpt = Checkpoint::open(file, ckpt_off, ckpt_len)?;
    let tensors = plan(&ckpt, layout)?;
    write_atomically(&out.safetensors, |w| write_safetensors(w, &ckpt, &tensors))
}

/// Pieces of a SentencePiece `.vocab` file (`piece\tscore` per line), in id
/// order: the same list as an MLX conversion's `joint.vocabulary`.
pub fn spm_vocab(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    Ok(text
        .lines()
        .map(|l| l.split('\t').next().unwrap_or("").to_string())
        .collect())
}

fn write_atomically(
    dest: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let tmp = dest.with_extension("partial");
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
    write(&mut w)?;
    w.flush()?;
    w.get_ref().sync_all()?;
    drop(w);
    fs::rename(&tmp, dest)?;
    Ok(())
}

// ===== tar =====

/// `(name, data offset, size)` of every regular file in a ustar/GNU tar.
fn tar_members(file: &mut File) -> Result<Vec<(String, u64, u64)>> {
    let total = file.metadata()?.len();
    let mut members = Vec::new();
    let mut pos = 0u64;
    let mut header = [0u8; 512];
    while pos + 512 <= total {
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut header)?;
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let name = cstr(&header[0..100]);
        let size = tar_size(&header[124..136])?;
        let kind = header[156];
        let prefix = cstr(&header[345..500]);
        let name = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if kind == b'0' || kind == 0 {
            members.push((name, pos + 512, size));
        }
        pos += 512 + size.div_ceil(512) * 512;
    }
    Ok(members)
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

fn tar_size(field: &[u8]) -> Result<u64> {
    if field[0] & 0x80 != 0 {
        // GNU base-256 for sizes past 8 GiB.
        return Ok(field[1..]
            .iter()
            .fold(0u64, |acc, &b| (acc << 8) | u64::from(b)));
    }
    let s = cstr(field);
    let s = s.trim_matches(|c: char| c == ' ' || c == '\0');
    u64::from_str_radix(s, 8).map_err(|e| anyhow!("bad tar size {s:?}: {e}"))
}

// ===== PyTorch zip checkpoint =====

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype {
    F32,
    BF16,
    I64,
}

#[derive(Clone, Debug)]
struct TensorRef {
    storage: String,
    dtype: Dtype,
    /// In elements.
    offset: u64,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

struct Checkpoint {
    file: RefCell<File>,
    /// Zip entry name → (absolute file offset of its data, size).
    entries: HashMap<String, (u64, u64)>,
    /// State-dict key → tensor, in checkpoint order.
    tensors: Vec<(String, TensorRef)>,
}

impl Checkpoint {
    /// Read the zip at `[base, base + len)` of `file` and its `data.pkl`.
    fn open(mut file: File, base: u64, len: u64) -> Result<Self> {
        let entries = zip_entries(&mut file, base, len)?;
        let (_, &pkl) = entries
            .iter()
            .find(|(n, _)| n.ends_with("/data.pkl") || n.as_str() == "data.pkl")
            .ok_or_else(|| anyhow!("data.pkl not found in model_weights.ckpt"))?;
        let (pkl_off, pkl_len) = pkl;
        let mut pkl = vec![0u8; pkl_len as usize];
        file.seek(SeekFrom::Start(pkl_off))?;
        file.read_exact(&mut pkl)?;
        let tensors = state_dict(&pkl)?;
        Ok(Self {
            file: RefCell::new(file),
            entries,
            tensors,
        })
    }

    fn get(&self, key: &str) -> Result<&TensorRef> {
        self.tensors
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, t)| t)
            .ok_or_else(|| anyhow!("checkpoint has no tensor {key}"))
    }

    /// A tensor's values in row-major order, as f32.
    fn read_f32(&self, t: &TensorRef) -> Result<Vec<f32>> {
        let width = match t.dtype {
            Dtype::F32 => 4,
            Dtype::BF16 => 2,
            Dtype::I64 => bail!("expected a float tensor"),
        };
        let n: usize = t.shape.iter().product();
        // A size-1 axis's stride is arbitrary in PyTorch; only the others must
        // be row-major.
        let contiguous = row_major_strides(&t.shape);
        let row_major = t
            .shape
            .iter()
            .zip(t.stride.iter().zip(&contiguous))
            .all(|(&d, (s, c))| d == 1 || s == c);
        if !row_major {
            bail!(
                "non-contiguous tensor (stride {:?}, shape {:?})",
                t.stride,
                t.shape
            );
        }
        let suffix = format!("/data/{}", t.storage);
        let (data_off, size) = self
            .entries
            .iter()
            .find(|(name, _)| name.ends_with(&suffix))
            .map(|(_, &entry)| entry)
            .ok_or_else(|| anyhow!("storage {} not found", t.storage))?;
        if (t.offset + n as u64) * width > size {
            bail!("tensor runs past its storage {}", t.storage);
        }
        let mut bytes = vec![0u8; n * width as usize];
        let mut f = self.file.borrow_mut();
        f.seek(SeekFrom::Start(data_off + t.offset * width))?;
        f.read_exact(&mut bytes)?;
        Ok(match t.dtype {
            Dtype::BF16 => bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect(),
            _ => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        })
    }
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut stride = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    stride
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// Entry name → (absolute offset, size) of its (stored) data, for the zip occupying
/// `[base, base + len)` of `file`. Handles zip64, which `torch.save` writes
/// for large archives.
fn zip_entries(file: &mut File, base: u64, len: u64) -> Result<HashMap<String, (u64, u64)>> {
    // The end-of-central-directory record sits in the last 64 KiB + 22 bytes.
    let tail_len = len.min(65_557 + 20);
    let mut tail = vec![0u8; tail_len as usize];
    file.seek(SeekFrom::Start(base + len - tail_len))?;
    file.read_exact(&mut tail)?;
    let eocd = (0..=tail.len() - 22)
        .rev()
        .find(|&i| u32_at(&tail, i) == 0x0605_4b50)
        .ok_or_else(|| anyhow!("model_weights.ckpt is not a zip"))?;
    let mut count = u64::from(u16_at(&tail, eocd + 10));
    let mut cd_size = u64::from(u32_at(&tail, eocd + 12));
    let mut cd_off = u64::from(u32_at(&tail, eocd + 16));
    if eocd >= 20 && u32_at(&tail, eocd - 20) == 0x0706_4b50 {
        // zip64 locator → zip64 end-of-central-directory record.
        let z64_off = u64_at(&tail, eocd - 20 + 8);
        let mut rec = [0u8; 56];
        file.seek(SeekFrom::Start(base + z64_off))?;
        file.read_exact(&mut rec)?;
        if u32_at(&rec, 0) != 0x0606_4b50 {
            bail!("bad zip64 end of central directory");
        }
        count = u64_at(&rec, 32);
        cd_size = u64_at(&rec, 40);
        cd_off = u64_at(&rec, 48);
    }
    let mut cd = vec![0u8; cd_size as usize];
    file.seek(SeekFrom::Start(base + cd_off))?;
    file.read_exact(&mut cd)?;

    let mut entries = HashMap::new();
    let mut p = 0usize;
    for _ in 0..count {
        if u32_at(&cd, p) != 0x0201_4b50 {
            bail!("bad zip central directory entry");
        }
        let method = u16_at(&cd, p + 10);
        let comp_size32 = u32_at(&cd, p + 20);
        let size32 = u32_at(&cd, p + 24);
        let name_len = usize::from(u16_at(&cd, p + 28));
        let extra_len = usize::from(u16_at(&cd, p + 30));
        let comment_len = usize::from(u16_at(&cd, p + 32));
        let mut local = u64::from(u32_at(&cd, p + 42));
        let mut size = u64::from(size32);
        let name = String::from_utf8_lossy(&cd[p + 46..p + 46 + name_len]).into_owned();
        if method != 0 {
            bail!("zip entry {name} is compressed (method {method})");
        }
        if local == 0xFFFF_FFFF || size32 == 0xFFFF_FFFF {
            // zip64 extra: the 0xFFFFFFFF fields, in order size, comp size, offset.
            let extra = &cd[p + 46 + name_len..p + 46 + name_len + extra_len];
            let mut q = 0usize;
            while q + 4 <= extra.len() {
                let id = u16_at(extra, q);
                let n = usize::from(u16_at(extra, q + 2));
                if id == 0x0001 {
                    let mut f = q + 4;
                    if size32 == 0xFFFF_FFFF {
                        size = u64_at(extra, f);
                        f += 8;
                    }
                    if comp_size32 == 0xFFFF_FFFF {
                        f += 8;
                    }
                    if local == 0xFFFF_FFFF {
                        local = u64_at(extra, f);
                    }
                }
                q += 4 + n;
            }
        }
        let mut lh = [0u8; 30];
        file.seek(SeekFrom::Start(base + local))?;
        file.read_exact(&mut lh)?;
        if u32_at(&lh, 0) != 0x0403_4b50 {
            bail!("bad zip local header for {name}");
        }
        let data = base + local + 30 + u64::from(u16_at(&lh, 26)) + u64::from(u16_at(&lh, 28));
        entries.insert(name, (data, size));
        p += 46 + name_len + extra_len + comment_len;
    }
    Ok(entries)
}

// ===== pickle =====

#[derive(Clone, Debug)]
enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float,
    Str(String),
    Tuple(Vec<Value>),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    Global(String),
    PersId(Box<Value>),
    Tensor(TensorRef),
    Mark,
}

impl Value {
    fn as_int(&self) -> Result<i64> {
        match self {
            Value::Int(i) => Ok(*i),
            Value::Bool(b) => Ok(i64::from(*b)),
            other => Err(anyhow!("expected int, got {other:?}")),
        }
    }
    fn as_usizes(&self) -> Result<Vec<usize>> {
        match self {
            Value::Tuple(v) => v.iter().map(|x| Ok(x.as_int()? as usize)).collect(),
            other => Err(anyhow!("expected tuple, got {other:?}")),
        }
    }
}

/// Run the pickle of a `torch.save`d state dict and return its tensors.
fn state_dict(pkl: &[u8]) -> Result<Vec<(String, TensorRef)>> {
    let mut stack: Vec<Value> = Vec::new();
    let mut memo: HashMap<u32, Value> = HashMap::new();
    let mut p = 0usize;
    let take = |p: &mut usize, n: usize| -> Result<&[u8]> {
        let s = pkl
            .get(*p..*p + n)
            .ok_or_else(|| anyhow!("truncated pickle"))?;
        *p += n;
        Ok(s)
    };
    fn pop(stack: &mut Vec<Value>) -> Result<Value> {
        stack.pop().ok_or_else(|| anyhow!("pickle stack underflow"))
    }
    fn pop_mark(stack: &mut Vec<Value>) -> Result<Vec<Value>> {
        let m = stack
            .iter()
            .rposition(|v| matches!(v, Value::Mark))
            .ok_or_else(|| anyhow!("pickle MARK missing"))?;
        let items = stack.split_off(m + 1);
        stack.pop();
        Ok(items)
    }
    loop {
        let op = take(&mut p, 1)?[0];
        match op {
            0x80 => {
                take(&mut p, 1)?; // PROTO
            }
            b'.' => break, // STOP
            b'}' => stack.push(Value::Dict(Rc::default())),
            b']' => stack.push(Value::List(Rc::default())),
            b')' => stack.push(Value::Tuple(Vec::new())),
            b'(' => stack.push(Value::Mark),
            b'N' => stack.push(Value::None),
            0x88 => stack.push(Value::Bool(true)),
            0x89 => stack.push(Value::Bool(false)),
            b'K' => stack.push(Value::Int(i64::from(take(&mut p, 1)?[0]))),
            b'M' => {
                let b = take(&mut p, 2)?;
                stack.push(Value::Int(i64::from(u16_at(b, 0))));
            }
            b'J' => {
                let b = take(&mut p, 4)?;
                stack.push(Value::Int(i64::from(i32::from_le_bytes(
                    b.try_into().unwrap(),
                ))));
            }
            0x8a => {
                // LONG1: little-endian two's complement.
                let n = usize::from(take(&mut p, 1)?[0]);
                let b = take(&mut p, n)?;
                let mut v: i64 = 0;
                for (i, &byte) in b.iter().enumerate().take(8) {
                    v |= i64::from(byte) << (8 * i);
                }
                if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(Value::Int(v));
            }
            b'G' => {
                let b = take(&mut p, 8)?;
                let _ = b;
                stack.push(Value::Float);
            }
            b'X' => {
                let n = u32_at(take(&mut p, 4)?, 0) as usize;
                let s = String::from_utf8_lossy(take(&mut p, n)?).into_owned();
                stack.push(Value::Str(s));
            }
            0x8c => {
                let n = usize::from(take(&mut p, 1)?[0]);
                let s = String::from_utf8_lossy(take(&mut p, n)?).into_owned();
                stack.push(Value::Str(s));
            }
            b'c' => {
                let mut line = || -> Result<String> {
                    let end = pkl[p..]
                        .iter()
                        .position(|&c| c == b'\n')
                        .ok_or_else(|| anyhow!("bad GLOBAL"))?;
                    let s = String::from_utf8_lossy(&pkl[p..p + end]).into_owned();
                    p += end + 1;
                    Ok(s)
                };
                let module = line()?;
                let name = line()?;
                stack.push(Value::Global(format!("{module}.{name}")));
            }
            b'q' => {
                let i = u32::from(take(&mut p, 1)?[0]);
                memo.insert(
                    i,
                    stack
                        .last()
                        .cloned()
                        .ok_or_else(|| anyhow!("empty stack"))?,
                );
            }
            b'r' => {
                let i = u32_at(take(&mut p, 4)?, 0);
                memo.insert(
                    i,
                    stack
                        .last()
                        .cloned()
                        .ok_or_else(|| anyhow!("empty stack"))?,
                );
            }
            b'h' => {
                let i = u32::from(take(&mut p, 1)?[0]);
                stack.push(
                    memo.get(&i)
                        .cloned()
                        .ok_or_else(|| anyhow!("memo {i} missing"))?,
                );
            }
            b'j' => {
                let i = u32_at(take(&mut p, 4)?, 0);
                stack.push(
                    memo.get(&i)
                        .cloned()
                        .ok_or_else(|| anyhow!("memo {i} missing"))?,
                );
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(Value::Tuple(items));
            }
            0x85..=0x87 => {
                let n = usize::from(op - 0x84);
                let at = stack
                    .len()
                    .checked_sub(n)
                    .ok_or_else(|| anyhow!("stack underflow"))?;
                let items = stack.split_off(at);
                stack.push(Value::Tuple(items));
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                stack.push(Value::PersId(Box::new(pid)));
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let func = pop(&mut stack)?;
                stack.push(reduce(func, args)?);
            }
            b'b' => {
                pop(&mut stack)?; // BUILD: state (e.g. an OrderedDict's _metadata) is not needed
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                match stack.last() {
                    Some(Value::Dict(d)) => d.borrow_mut().push((k, v)),
                    _ => bail!("SETITEM on a non-dict"),
                }
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                match stack.last() {
                    Some(Value::Dict(d)) => {
                        let mut d = d.borrow_mut();
                        for kv in items.chunks_exact(2) {
                            d.push((kv[0].clone(), kv[1].clone()));
                        }
                    }
                    _ => bail!("SETITEMS on a non-dict"),
                }
            }
            b'a' => {
                let v = pop(&mut stack)?;
                match stack.last() {
                    Some(Value::List(l)) => l.borrow_mut().push(v),
                    _ => bail!("APPEND on a non-list"),
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                match stack.last() {
                    Some(Value::List(l)) => l.borrow_mut().extend(items),
                    _ => bail!("APPENDS on a non-list"),
                }
            }
            other => bail!("unsupported pickle opcode 0x{other:02x} at {}", p - 1),
        }
    }
    let root = pop(&mut stack)?;
    let Value::Dict(d) = root else {
        bail!("checkpoint root is not a dict");
    };
    let d = d.borrow();
    let mut out = Vec::with_capacity(d.len());
    for (k, v) in d.iter() {
        if let (Value::Str(k), Value::Tensor(t)) = (k, v) {
            out.push((k.clone(), t.clone()));
        }
    }
    Ok(out)
}

fn reduce(func: Value, args: Value) -> Result<Value> {
    let Value::Global(name) = func else {
        bail!("REDUCE on {func:?}");
    };
    let Value::Tuple(args) = args else {
        bail!("REDUCE args are not a tuple");
    };
    match name.as_str() {
        "collections.OrderedDict" => Ok(Value::Dict(Rc::default())),
        "torch._utils._rebuild_tensor_v2" => {
            // (storage, storage_offset, size, stride, requires_grad, backward_hooks[, metadata])
            let Some(Value::PersId(pid)) = args.first() else {
                bail!("tensor without a storage");
            };
            let Value::Tuple(pid) = pid.as_ref() else {
                bail!("bad storage id");
            };
            // ('storage', torch.<X>Storage, key, location, numel)
            let dtype = match pid.get(1) {
                Some(Value::Global(g)) if g == "torch.FloatStorage" => Dtype::F32,
                Some(Value::Global(g)) if g == "torch.BFloat16Storage" => Dtype::BF16,
                Some(Value::Global(g)) if g == "torch.LongStorage" => Dtype::I64,
                other => bail!("unsupported storage type {other:?}"),
            };
            let Some(Value::Str(storage)) = pid.get(2) else {
                bail!("bad storage key");
            };
            Ok(Value::Tensor(TensorRef {
                storage: storage.clone(),
                dtype,
                offset: args.get(1).ok_or_else(|| anyhow!("no offset"))?.as_int()? as u64,
                shape: args.get(2).ok_or_else(|| anyhow!("no size"))?.as_usizes()?,
                stride: args
                    .get(3)
                    .ok_or_else(|| anyhow!("no stride"))?
                    .as_usizes()?,
            }))
        }
        other => bail!("unsupported pickle callable {other}"),
    }
}

// ===== conversion =====

/// How one output tensor is made from the checkpoint.
enum Source {
    /// A tensor with its axes permuted (`None`: as is), then reshaped.
    Copy {
        key: String,
        perm: Option<Vec<usize>>,
    },
    /// The element-wise sum of two tensors (LSTM's two biases).
    Sum(String, String),
}

struct Out {
    name: String,
    shape: Vec<usize>,
    source: Source,
}

/// The output tensors for `layout`, named as the MLX loaders expect.
fn plan(ckpt: &Checkpoint, layout: Layout) -> Result<Vec<Out>> {
    let mut out = Vec::new();
    for (key, t) in &ckpt.tensors {
        if t.dtype == Dtype::I64 || key.starts_with("ctc_decoder.") {
            continue; // num_batches_tracked; the CTC head is unused
        }
        let copy = |name: String, shape: Vec<usize>, perm: Option<Vec<usize>>| Out {
            name,
            shape,
            source: Source::Copy {
                key: key.clone(),
                perm,
            },
        };
        let permuted = |perm: &[usize]| perm.iter().map(|&i| t.shape[i]).collect::<Vec<_>>();
        let is_conv = key.starts_with("encoder.")
            && (key.contains(".conv.pointwise_conv")
                || key.contains(".conv.depthwise_conv")
                || key.starts_with("encoder.pre_encode.conv."))
            && key.ends_with(".weight")
            && t.shape.len() >= 3;

        if is_conv {
            // PyTorch [O, I, (H,) W] → MLX [O, (H,) W, I].
            let perm: Vec<usize> = if t.shape.len() == 4 {
                vec![0, 2, 3, 1]
            } else {
                vec![0, 2, 1]
            };
            out.push(copy(key.clone(), permuted(&perm), Some(perm)));
        } else if key.starts_with("encoder.") {
            out.push(copy(key.clone(), t.shape.clone(), None));
        } else if let Some(rest) = key.strip_prefix("preprocessor.featurizer.") {
            if layout == Layout::Haas {
                // fb [1, 128, 257] → [128, 257]; window as is.
                let shape = t.shape.iter().copied().filter(|&d| d != 1).collect();
                out.push(copy(rest.to_string(), shape, None));
            }
        } else {
            match layout {
                Layout::Parakeet => parakeet_decoder(ckpt, key, t, &mut out)?,
                Layout::Haas => {
                    let (name, shape) = haas_decoder_name(key, &t.shape)?;
                    out.push(copy(name, shape, None));
                }
            }
        }
    }
    Ok(out)
}

/// Parakeet's LSTM is stored per layer as `Wx`, `Wh` and one summed bias.
fn parakeet_decoder(ckpt: &Checkpoint, key: &str, t: &TensorRef, out: &mut Vec<Out>) -> Result<()> {
    const LSTM: &str = "decoder.prediction.dec_rnn.lstm.";
    let Some(rest) = key.strip_prefix(LSTM) else {
        out.push(Out {
            name: key.to_string(),
            shape: t.shape.clone(),
            source: Source::Copy {
                key: key.to_string(),
                perm: None,
            },
        });
        return Ok(());
    };
    let (kind, layer) = rest
        .rsplit_once("_l")
        .ok_or_else(|| anyhow!("unexpected LSTM tensor {key}"))?;
    let name = |s: &str| format!("{LSTM}{layer}.{s}");
    match kind {
        "weight_ih" | "weight_hh" => out.push(Out {
            name: name(if kind == "weight_ih" { "Wx" } else { "Wh" }),
            shape: t.shape.clone(),
            source: Source::Copy {
                key: key.to_string(),
                perm: None,
            },
        }),
        "bias_ih" => {
            let hh = format!("{LSTM}bias_hh_l{layer}");
            ckpt.get(&hh)?;
            out.push(Out {
                name: name("bias"),
                shape: t.shape.clone(),
                source: Source::Sum(key.to_string(), hh),
            });
        }
        "bias_hh" => {} // summed into bias_ih's
        _ => bail!("unexpected LSTM tensor {key}"),
    }
    Ok(())
}

/// NeMo name → `mrjnzzz/Haas-ja-v1.0-mlx` name (and shape) for Haas's
/// decoder and joint.
fn haas_decoder_name(key: &str, shape: &[usize]) -> Result<(String, Vec<usize>)> {
    let same = |name: String| Ok((name, shape.to_vec()));
    if key == "decoder.prediction.embed.weight" {
        return same("embed.weight".into());
    }
    if let Some(rest) = key.strip_prefix("joint.") {
        let rest = rest
            .replacen("pred.", "joint_pred.", 1)
            .replacen("enc.", "joint_enc.", 1)
            .replacen("joint_net.2.", "joint_out.", 1);
        return same(rest);
    }
    let rest = key
        .strip_prefix("decoder.prediction.dec_rnn.")
        .ok_or_else(|| anyhow!("unexpected Haas tensor {key}"))?;
    let name = format!("prediction.{rest}")
        .replace(".f_proj.0.", ".f_proj.first.")
        .replace(".f_proj.1.", ".f_proj.second.")
        .replace(".g_proj.0.", ".g_proj.first.")
        .replace(".g_proj.1.", ".g_proj.second.")
        .replace(".o_norm.weight", ".o_norm_weight");
    for c in ["q", "k", "v"] {
        if name.ends_with(&format!(".{c}_conv1d.weight")) {
            // Depthwise causal conv [C, 1, K] → [C, K].
            let name = name.replace(&format!(".{c}_conv1d.weight"), &format!(".{c}_conv_weight"));
            return Ok((name, vec![shape[0], shape[2]]));
        }
    }
    same(name)
}

fn write_safetensors(w: &mut impl Write, ckpt: &Checkpoint, tensors: &[Out]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for t in tensors {
        let bytes = t.shape.iter().product::<usize>() * 4;
        header.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": t.shape,
                "data_offsets": [offset, offset + bytes],
            }),
        );
        offset += bytes;
    }
    let mut json = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while json.len() % 8 != 0 {
        json.push(b' ');
    }
    w.write_all(&(json.len() as u64).to_le_bytes())?;
    w.write_all(&json)?;
    for t in tensors {
        let values = match &t.source {
            Source::Copy { key, perm } => {
                let src = ckpt.get(key)?;
                let v = ckpt.read_f32(src)?;
                match perm {
                    Some(perm) => permute(&v, &src.shape, perm),
                    None => v,
                }
            }
            Source::Sum(a, b) => {
                let a = ckpt.read_f32(ckpt.get(a)?)?;
                let b = ckpt.read_f32(ckpt.get(b)?)?;
                a.iter().zip(&b).map(|(x, y)| x + y).collect()
            }
        };
        if values.len() != t.shape.iter().product::<usize>() {
            bail!(
                "{}: {} values for shape {:?}",
                t.name,
                values.len(),
                t.shape
            );
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&bytes)?;
    }
    Ok(())
}

/// Row-major `data` of `shape` with its axes reordered by `perm`.
fn permute(data: &[f32], shape: &[usize], perm: &[usize]) -> Vec<f32> {
    let out_shape: Vec<usize> = perm.iter().map(|&i| shape[i]).collect();
    let in_stride = row_major_strides(shape);
    // Stride in the input of each output axis.
    let stride: Vec<usize> = perm.iter().map(|&i| in_stride[i]).collect();
    let n = data.len();
    let mut out = Vec::with_capacity(n);
    let mut idx = vec![0usize; out_shape.len()];
    for _ in 0..n {
        let src: usize = idx.iter().zip(&stride).map(|(i, s)| i * s).sum();
        out.push(data[src]);
        for d in (0..idx.len()).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permute_moves_channels_last() {
        // [O=2, I=3, W=1] → [O, W, I]
        let v: Vec<f32> = (0..6).map(|x| x as f32).collect();
        assert_eq!(permute(&v, &[2, 3, 1], &[0, 2, 1]), v);
        // [O=1, I=2, H=2, W=1] → [O, H, W, I]
        let v = vec![0., 1., 2., 3.]; // (i, h): (0,0)=0 (0,1)=1 (1,0)=2 (1,1)=3
        assert_eq!(
            permute(&v, &[1, 2, 2, 1], &[0, 2, 3, 1]),
            vec![0., 2., 1., 3.]
        );
    }

    #[test]
    fn haas_names() {
        let n = |k: &str, s: &[usize]| haas_decoder_name(k, s).unwrap();
        assert_eq!(n("joint.joint_net.2.bias", &[3078]).0, "joint_out.bias");
        assert_eq!(n("joint.pred.weight", &[640, 640]).0, "joint_pred.weight");
        assert_eq!(n("joint.enc.bias", &[640]).0, "joint_enc.bias");
        assert_eq!(
            n("decoder.prediction.dec_rnn.layers.1.g_proj.1.bias", &[320]).0,
            "prediction.layers.1.g_proj.second.bias"
        );
        assert_eq!(
            n(
                "decoder.prediction.dec_rnn.layers.0.k_conv1d.weight",
                &[320, 1, 4]
            ),
            (
                "prediction.layers.0.k_conv_weight".to_string(),
                vec![320, 4]
            )
        );
        assert_eq!(
            n("decoder.prediction.dec_rnn.layers.0.o_norm.weight", &[64]).0,
            "prediction.layers.0.o_norm_weight"
        );
        assert_eq!(
            n("decoder.prediction.dec_rnn.final_norm.bias", &[640]).0,
            "prediction.final_norm.bias"
        );
    }

    #[test]
    fn model_lookup() {
        for m in MODELS {
            assert_eq!(m.cache_repo, format!("models--{}", m.id.replace('/', "--")));
        }
        assert!(model("dena-ai/Haas-ja-v1.0-dialogue").is_some());
        assert!(model("mrjnzzz/Haas-ja-v1.0-mlx").is_none());
    }
}
