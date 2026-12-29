# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Echo is an offline voice input desktop application optimized for Apple Silicon. It uses Tauri 2.x for the desktop framework with a React frontend and Rust backend. Speech recognition and LLM post-processing run **fully in-process in Rust** (Apple MLX via `mlx-rs` + whisper.cpp via `whisper-rs`) — there is no Python sidecar.

## Tech Stack

- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS
- **Backend**: Tauri 2.x, Rust
- **ASR Engine**: fully in-process Rust — Whisper (whisper.cpp via `whisper-rs`), Parakeet-JA + Cohere (Apple MLX via `mlx-rs`). No Python sidecar.
- **VAD**: Silero VAD v5 via ONNX Runtime (`voice_activity_detector` crate), rubato for audio resampling
- **Post-Processing**: MLX LLM (Gemma 4 E4B 4-bit by default) for cleaning up transcription results and writing memo minutes
- **Database**: SQLite (`rusqlite` crate) for meeting recordings (the `memos` table)
- **Target Platform**: macOS 26.2+ on Apple Silicon (M1 or later; M5 gets MLX's NAX kernels)

## Common Commands

```bash
# Development
npm run tauri:dev         # Start development server with Tauri

# Build
npm run build             # Build frontend only
npm run tauri:build       # Build full desktop app

# Frontend only
npm run dev               # Start Vite dev server (no Tauri)

# Rust ASR engine (standalone CLI / parity harness in rust-asr/)
cd rust-asr && cargo build --release
../src-tauri/target/release/rust-asr run <audio_16k.wav> <lang>      # Whisper
../src-tauri/target/release/rust-asr pk-run <audio.wav>              # Parakeet-JA
../src-tauri/target/release/rust-asr haas-run <audio.wav>...         # Haas-JA
../src-tauri/target/release/rust-asr pp "<text>" [qwen3-model]       # Post-processing

# Release (creates tag and triggers GitHub Actions)
# First rename CHANGELOG.md's "## Unreleased" to "## v0.x.x — YYYY-MM-DD" and merge that:
# the workflow fails without the section (node scripts/changelog-section.mjs 0.x.x checks it)
git tag -a v0.x.x -m "Release v0.x.x - description"
git push origin v0.x.x
```

## Architecture

### Data Flow: Hotkey Mode

1. **Hotkey pressed** → `hotkey.rs` receives event, detects active app via `active_app.rs`
2. **Start recording** → `audio_capture.rs` captures audio to temp file
3. **Hotkey released** → `hotkey.rs` stops recording, triggers transcription
4. **Transcription** → `transcription.rs` calls the in-process engine with app context
5. **ASR Engine** → the active in-process Rust engine (Whisper / Parakeet / Cohere) does speech-to-text
6. **Post-Processing** (optional) → LLM cleans up filler words, self-corrections using custom prompt
7. **Result** → Emitted via Tauri events to React frontend
8. **Auto-insert** → Text inserted via clipboard + simulated paste

### Data Flow: Meeting (live transcript + notes)

The Meetings tab's Meeting card opens the meeting window (`start_meeting`), or meeting standby starts one by itself (below).

1. **Start** → `MeetingSession::start` (`meeting.rs`) inserts a `memos` row and `live::start_captures` starts the mic (`StreamingCapture`) and the system audio tap (`SystemAudioCapture`); it fails if the mic delivers no first frame within 3 s. If system audio can't start, only the mic is captured and the meeting shows a warning
2. **Chunking** → `live::audio_loop` cuts each source into 4–15 s chunks at pauses and records both sources mixed into `<app data>/recordings/memo-<timestamp>-<id>.wav`. Speech that follows ≥ 2 s of pause gets a chunk of its own (`split_at_speech`): Parakeet skips whole sentences that come after seconds of room noise. There is no VAD segmentation. The VAD is a second opinion, not a gate (`live::recognize`): a chunk it hears speech in is kept; one it hears none in is skipped unless it stands out from the noise floor (or, within 15 s of speech and while the other side is quiet, has any sound above it: in a noisy room a short chunk often passes neither check), and then transcribed but kept only with ≥ 6 letters (`MIN_UNHEARD_LETTERS`). This drops keyboard-click hallucinations ("キュウリ", "ピッ!") without losing speech Silero misses on some mics
3. **ASR** → `live::asr_worker` calls `ASREngine::transcribe_samples`, taking the engine lock per chunk. A mic chunk is split at its pauses where the other side starts or stops talking (`EchoDetector::split_turns`), so an echo and the user's reply don't share a line. Only the pieces said while the other side talks are held, then dropped if they are an echo of its transcript. Don't make the hold depend on having heard an echo first: a faint one in a noisy room takes minutes to detect from the audio, and leaks until then. Lines ("自分" / "相手") go out as `meeting-line`
4. **Notes** → every 3 min (60 s with Claude Code) the notes LLM revises the topics / decisions / actions / open questions (`meeting-items`)
5. **Stop** → the rest of the audio is transcribed, a final round runs, and the meeting is stored in its `memos` row (speaker-labelled transcript, items as minutes)

### Data Flow: Meeting Standby (auto-start a meeting, opt-in)

The main window's Meeting card toggles `meeting_standby` (`set_meeting_standby`). Nothing is transcribed or written to disk until a meeting starts.

1. **Listen** → `standby::resume` starts `live::start_captures` (mic + system audio) in `standby.rs`. Every frame goes into a 5-min ring buffer in memory (~40 MB)
2. **Detect** → a frame is speech when Silero hears it or it stays ≥ 12 dB over the noise floor for ≥ 4 frames (Silero heard ~0% of two real meetings on one mic). 10 s buckets with ≥ 10% speech count as talk. A meeting starts once a conversation has gone on for 3 min, with talk in 14 of the last 18 buckets, and the user (mic) talking in 6 of them and for ≥ 15% of the 3 min (27 s). The length is a setting (Settings → Meeting Detection, `meeting_standby_seconds`, 60–240 s in 10 s steps, `set_meeting_standby_seconds`); the bucket counts scale with it (`Window`: 1 min = talk in 5 of 6, mic in 2) and a listening standby picks a change up at its next bucket. 240 s is the cap so the window and its lead-in fit in the 5-min ring. System audio alone never starts one: listening to a recording or a webinar, even with a remark now and then, is not a meeting. Mic speech doesn't count while system audio is loud (speaker echo; a recording played through speakers as loud as −3 dB was heard as 0 s on the mic) or during hotkey dictation (`standby::set_dictating`). Check with `standby_playback` too
3. **Handoff** → the running captures and the buffered frames from 10 s before the conversation began go to `MeetingSession::start_with(Handoff)`. `Inputs::prepend` replays them into `audio_loop` ahead of live audio, so the WAV and transcript are one recording. The memo's `created_at` is moved back (`backdate_memo`). The meeting window is shown without taking focus, with a `notice`, and a popup appears under the menu bar icon (`notice::show`, below) since the window may be on another Space. The first notes round runs as soon as the buffered audio is transcribed (`Shared::caught_up`: the audio thread is past it and the ASR worker is waiting for a chunk), not 3 min later
4. **Auto-stop** → a meeting standby started stops itself after 3 min without a transcribed line (`AUTO_STOP_QUIET`)
5. **Resume** → standby pauses while any meeting runs (`start_meeting` calls `standby::pause`) and `notes_loop` resumes it when the meeting is done. The updater won't restart within 2 min of talk standby heard (`seconds_since_talk`)
6. Check detection with `ECHO_STANDBY_WAVS=a.wav,b.wav [ECHO_STANDBY_SECONDS=60] cargo test standby_replay -- --ignored --nocapture`; time the catch-up over the buffered audio with `standby_catch_up` (Haas-ja, M5, release: 190 s caught up in ~2 s, first line after 0.1 s)

### Memos (stored meetings → minutes)

Finished meetings, and voice memos recorded by earlier versions, are rows of the `memos` table, listed under the Meeting card (`MemoSection.tsx`, `MemoModal.tsx`). Re-processing one (`reprocess_memo` → `memo::start_processing`) works on its WAV:

1. **Chunking** → the WAV is streamed and cut into contiguous 20–28s chunks at the quietest point (`quietest_cut`). No VAD: every sample reaches the engine, because Silero misses audible speech on some microphones and anything it drops is gone from the transcript
2. **ASR** → each chunk goes through `ASREngine::transcribe_samples` (engine lock taken per chunk, so dictation can run between chunks) → `[MM:SS] text` transcript
3. **Minutes** → `generate_minutes` asks the notes LLM (`ASREngine::notes_llm`, chosen separately from the dictation post-processor) for 概要 / 議題と要点 / 決定事項 / アクションアイテム; transcripts over ~3500 chars are first reduced part-by-part into notes, then merged
4. **Frontend** → `memo-progress` events drive `useMemos.ts` / `MemoSection.tsx` / `MemoModal.tsx`

Memos left `recording`/`transcribing`/`summarizing` by an exit become `interrupted` at startup and can be re-processed from the UI.

Databases from before always-on was removed still hold its history (`transcriptions` + FTS). Nothing reads or creates it any more; it is left in place, not dropped.

### Local Transcription API (`local_api.rs`, opt-in)

Settings → Local Transcription API turns on an axum server bound to `127.0.0.1:<port>` only.
Every request needs `Authorization: Bearer <token>` (generated on first enable, regenerable);
that also keeps web pages out, since the server never answers CORS preflights.

- `POST /v1/audio/transcriptions` — OpenAI-compatible multipart: `file` (WAV read directly;
  m4a/mp3/aac/flac/caf via `afconvert`), `language` (default: the app's setting),
  `response_format` = `json` | `text` | `verbose_json`. `model` is ignored — the active ASR model is used
- `GET /v1/realtime?intent=transcription` — WebSocket streaming shaped like OpenAI's Realtime
  transcription (`local_api/realtime.rs`): `session.update` (`audio/pcm`, 8–48 kHz, default 24 kHz;
  `language`), `input_audio_buffer.append` (base64 PCM16, or a raw binary frame) / `.commit` / `.clear`.
  Each turn runs the hotkey's `PartialDecoder`: committed text goes out as append-only
  `…input_audio_transcription.delta` (already before the commit), the changing draft as
  `echo.transcription.draft`, and `…completed` after the commit decodes only the tail.
  Token also as subprotocol `openai-insecure-api-key.<token>`; requests with an `Origin` header
  (web pages) are refused, since browsers don't guard WebSockets with CORS
- `GET /health` — active model, or `busy` while the engine lock is held
- Sharing the engine: ≤ 28 s audio is one VAD-gated call (like a hotkey clip); longer audio goes
  through `memo::transcribe_chunked` (no VAD, lock per chunk). Dictation waits at most one chunk
- Check with `cargo test api_end_to_end -- --ignored --nocapture` and `realtime_end_to_end`
  (see their doc comments; run both with Parakeet and Whisper via `ECHO_API_MODEL`)
- `scripts/echo-transcribe [-l ja] [-f text|json|verbose_json] <audio>...` transcribes files from the
  shell through this API (port and token from `settings.json`; needs the app running with the API on)

### Notice Popup (`notice.rs`)

A small window (`notice`, `NoticeApp.tsx`) placed just below the menu bar icon (`tray_by_id(TRAY_ID).rect()`;
top right of the primary screen if that fails). It is `focusable: false` and shown with `orderFrontRegardless`, so it
never takes focus, and `make_window_transparent(…, false)` keeps it on every Space and over full-screen apps.
`notice::show(app, title, body, action, timeout_ms)` replaces the current notice; it hides itself after the timeout
unless hovered. One optional button: `open_meeting`, `restart_for_update` or `show_changelog` (`notice_action`).
Used when meeting standby starts a meeting, for a check for updates from the tray, and after an update.

### Changelog

`CHANGELOG.md` (user-facing, **in English**; `### Added` / `### Changed` / `### Fixed`) is bundled into the frontend (`src/lib/changelog.ts`, `?raw`) and shown by
`ChangelogModal` — after an update (the notice's "変更点を見る" → `show-changelog`, or the banner's 変更点) only
the sections newer than the previous version, from Settings → About every release. New entries go under
`## Unreleased` in the PR that makes the change; a release renames it (see Common Commands).

### Key Patterns

- **In-Process Engines (no sidecar)**: ASR and post-processing run natively in Rust via the `rust-asr` crate. `transcription.rs`'s `ASREngine` owns the loaded engines and dispatches by active model id. See "In-Process Rust ASR Engines" under Build & Release for details.
- **Lazy Model Loading**: Models are loaded on first use, not at startup. Status tracked via `ModelStatus`. Post-processor LLM auto-loads on app startup if enabled.
- **Global Hotkey**: Press-and-hold recording via tauri-plugin-global-shortcut. Logic in `hotkey.rs` handles both pressed and released states.
- **Dual Transcription Paths**: Transcription can be triggered via hotkey (handled entirely in Rust) or manual stop (via frontend hook).
- **Model Switching**: Users can switch between Whisper and Qwen3-ASR models at runtime via Settings panel.
- **Context-Aware Post-Processing**: Active app detection (via NSWorkspace API in `active_app.rs`) provides context for LLM-based cleanup. Customizable system prompts in Advanced Settings.
- **Live Capture (`live.rs`)**: shared by meetings and meeting standby. It captures mic + system audio as 512-sample (32 ms) 16 kHz frames and runs an audio thread that chunks at pauses and never waits on ASR (the chunk channel is unbounded). An ASR worker thread does the echo check. Callers plug in through `AudioObserver` (levels) and the `on_line` callback.

### ASR Model Support

Three model families are supported with different MLX-Audio APIs:

**Whisper models** (OpenAI):
- Uses `mlx_audio.stt.utils.load_model` + `generate_transcription`
- Requires separate `WhisperProcessor` from transformers
- Language: ISO codes ("en", "ja", etc.) or None for auto-detect

**Qwen3-ASR models** (Alibaba):
- Uses `mlx_audio.stt.load` + `model.generate()`
- Self-contained, no separate processor needed
- Language: Full names ("English", "Japanese") - does NOT accept None

**Cohere Transcribe** (Cohere Labs, 2B params — **gated model**):
- Uses `mlx_audio.stt.load` + `model.generate()` (same entry point as Qwen3)
- Language: ISO codes ("en", "ja", "zh", etc.) — supports 14 languages
- Apache 2.0 license but the official `CohereLabs/cohere-transcribe-03-2026` repo is gated on HuggingFace
- Users must accept the license on the HF model page and provide a personal access token via Settings → Gated Models (Advanced)
- BF16 weights (~4GB download); no MLX quantization exists in non-gated form that respects upstream gating
- Tokenizer uses SentencePiece — `--hidden-import sentencepiece` required for PyInstaller

### Post-Processing Pipeline

Optional LLM-based cleanup using Gemma 4 E4B (`mlx-community/gemma-4-e4b-it-4bit`, default; Qwen3.5-4B/2B and the older Qwen3 models are selectable):

**Default behavior** (SYSTEM_PROMPT in `rust-asr/src/llm/mod.rs`):
- Removes filler words (um, uh, like, あの, えーと, etc.)
- Handles self-corrections ("3時に、いや4時に" → "4時に")
- Applies user dictionary replacements
- Context-aware formatting based on active app (e.g., polite language for email clients)

**Customization**:
- Users can edit system prompt via Advanced Settings in UI
- Custom prompts stored in `PostProcessSettings.custom_prompt`
- Active app info (bundle ID, app name) passed to LLM for context-aware output

**Performance**:
- Model auto-loads on app startup if post-processing enabled
- Gemma 4 E4B (release build, M5): a one-sentence cleanup ~0.5–1 s, a 500-char dictation ~5 s;
  decode ~42 tok/s, on par with mlx-lm
- Always no-think. SYSTEM_PROMPT's leading `/no_think` is a Qwen directive; the Gemma
  template drops it

### Important Files

- `src-tauri/src/lib.rs` - Tauri commands, app state (Settings, RecordingState, ASREngine, PostProcessSettings)
- `src-tauri/src/hotkey.rs` - Hotkey press/release handling, coordinates recording + transcription
- `src-tauri/src/notice.rs` - Popup under the menu bar icon (meeting detected, update checks, after an update)
- `src-tauri/src/sound.rs` - Dictation sounds (`sounds/dictation-start.wav` when the popup appears, `dictation-done.wav` when the transcript is ready), embedded and played with NSSound
- `src-tauri/src/transcription.rs` - `ASREngine`: owns + dispatches the in-process Rust engines (ASR + post-processing)
- `src-tauri/src/active_app.rs` - Active application detection via NSWorkspace API
- `src-tauri/src/live.rs` - Live capture shared by meetings and standby: mic + system audio, chunking at pauses, ASR worker with echo check
- `src-tauri/src/meeting.rs` - Meeting companion: live transcript, notes rounds, stored as a memo
- `src-tauri/src/vad.rs` - Silero VAD v5 wrapper (ONNX Runtime via `voice_activity_detector` crate)
- `src-tauri/src/audio_capture.rs` - Audio recording (hotkey mode) + streaming capture (live capture, with rubato resampling)
- `src-tauri/src/database.rs` - SQLite storage for the `memos` table
- `src-tauri/src/claude_code.rs` - Opt-in `claude -p` backend for minutes / meeting notes
- `src-tauri/src/local_api.rs` - Opt-in local HTTP transcription API (127.0.0.1, Bearer token, OpenAI-compatible); `local_api/realtime.rs` streams over WebSocket
- `src-tauri/src/standby.rs` - Meeting standby: 5-min ring buffer + talk detector; hands its captures to a meeting when a conversation goes on for 3 min
- `src-tauri/src/memo.rs` - Stored memos: chunked re-transcription of a WAV (also used by the local API) + LLM meeting minutes
- `src/hooks/useTranscription.ts` - React hook for hotkey transcription state
- `src/hooks/useMemos.ts` / `src/components/MemoSection.tsx` - The list of stored meetings
- `scripts/echo-transcribe` - Transcribe files from the shell through the local API
- `src/lib/tauri.ts` - TypeScript bindings for Tauri commands
- `rust-asr/` - in-process Rust ASR engines (Whisper, Parakeet-JA, Cohere) + Qwen3 post-processor; consumed by `transcription.rs`

## Configuration

### Settings (stored in app state)

- `hotkey`: Recording shortcut (default: "CommandOrControl+Shift+Space")
- `language`: Recognition language ("auto" or ISO code like "ja", "en")
- `auto_insert`: Auto-paste transcription to active app (boolean)
- `device_name`: Audio input device selection
- `postprocess`: Post-processing settings object
  - `enabled`: Enable LLM-based cleanup (removes fillers, self-corrections)
  - `dictionary`: Custom word replacements (e.g., "GPT" → "GPT-4")
  - `custom_prompt`: Optional custom system prompt (null = use default)
- `notes_claude`: Write minutes / meeting notes with the local Claude Code CLI (`enabled`, `model` alias; off by default, not offline)
- `meeting_standby`: Listen for conversations and start a meeting by itself (off by default, set via `set_meeting_standby`)
- `meeting_standby_seconds`: How long a conversation goes on before standby starts a meeting (default 180, 60–240; set via `set_meeting_standby_seconds`)
- `local_api`: Local transcription API (`enabled`, `port` default 47700, `token`; off by default, set via `set_local_api`)
- `gated_access`: Gated HuggingFace model access (off by default)
  - `enabled`: User must explicitly opt in before gated models appear in the picker
  - `hf_token`: HuggingFace personal access token (read scope) — stored in plaintext `settings.json` matching the HF CLI's own `~/.cache/huggingface/token` model

### Available Models

Qwen3-ASR (recommended for accuracy, especially CJK):
- `mlx-community/Qwen3-ASR-0.6B-8bit` (default)
- `mlx-community/Qwen3-ASR-1.7B-8bit`

Parakeet / Haas (Japanese; non-gated):
- `mlx-community/parakeet-tdt_ctc-0.6b-ja`, `mrjnzzz/Haas-ja-v1.0-mlx`
- `dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue`, `dena-ai/Haas-ja-v1.0-dialogue` (conversational fine-tunes; `.nemo` converted on first load)

Cohere Transcribe (gated; 14 languages including JA/ZH/KO; strong on clean read-speech):
- `CohereLabs/cohere-transcribe-03-2026` — requires HF token + license acceptance (see Gated Access below)

Whisper:
- `mlx-community/whisper-large-v3-turbo`
- `mlx-community/whisper-large-v3`
- `mlx-community/whisper-medium`
- `mlx-community/whisper-small`
- `mlx-community/whisper-base`
- `mlx-community/whisper-tiny`

### Gated Model Access

Some ASR models (currently Cohere Transcribe) require HuggingFace authentication and license acceptance. Echo handles this via the `Settings → Gated Models (Advanced)` panel:

1. User accepts the model license on the upstream HF page (e.g. `huggingface.co/CohereLabs/cohere-transcribe-03-2026`).
2. User creates a read-scoped HF token at `huggingface.co/settings/tokens` and enters it into Echo's Advanced settings.
3. Token is persisted via `tauri-plugin-store` in `settings.json`.
4. On sidecar spawn (`transcription.rs:start()`), the token is passed via `HF_TOKEN` env var if `gated_access.enabled`.
5. Mid-session token changes flow through `set_hf_token` JSON-RPC, which updates `os.environ["HF_TOKEN"]` in the live Python process — no restart needed.
6. The token never appears in logs (only its length).
7. When `gated_access.enabled` is false, gated models are filtered out of the model picker.

### macOS Permissions

Microphone access requires `NSMicrophoneUsageDescription` in `src-tauri/Info.plist`.

### Model Cache Location

Models are cached in the app-managed directory:
- **macOS**: `~/Library/Caches/io.qluto.echo/huggingface/`

This ensures models are removed when the app is uninstalled. The following environment variables are set when starting the Python engine:
- `HF_HOME`: Hugging Face Hub cache (Whisper, Qwen3-ASR models)
- `TORCH_HOME`: PyTorch Hub cache (Silero VAD model)

## Build & Release Process

### In-Process Rust ASR Engines (`rust-asr/`)

Four ASR model families run **fully in Rust in-process** (no Python sidecar) via the
`rust-asr` crate:
- **Whisper** (the non-gated **default**) → `WhisperEngine`, backed by
  whisper.cpp through `whisper-rs` on Metal. Downloads a ggml model from
  `ggerganov/whisper.cpp` (mapped from the `mlx-community/whisper-*` id) into the
  shared HF cache. `whisper-large-v3-turbo` is the default.
- **Parakeet TDT (JA)** → `ParakeetEngine`, a full-Rust MLX port of
  `mlx-community/parakeet-tdt_ctc-0.6b-ja` (NVIDIA FastConformer encoder + TDT
  transducer decoder; CC-BY-4.0, non-gated). Japanese-specialized (CER 6.4% on
  JSUT), ~160 ms inference. The FastConformer encoder shares the Cohere port's
  building blocks; the TDT decoder is a hand-rolled 2-layer LSTM prediction net
  + joint net + greedy transducer loop. f32 weights, no quantization.
- **Haas-ja-v1.0 (JA)** → `HaasEngine` (`rust-asr/src/haas/`), Third
  Intelligence's Parakeet-TDT variant (Apache-2.0, non-gated): the same
  FastConformer encoder as Parakeet (`parakeet/encoder.rs`; 128-mel input, no
  biases) and a TDT decoder whose prediction net is 2 layers of Kimi Delta
  Attention instead of an LSTM (recurrent form only, `haas/kda.rs`, following
  fla 0.5.2's naive reference). Weights: the unofficial MLX conversion
  `mrjnzzz/Haas-ja-v1.0-mlx`, **pinned to a commit** (`HAAS_REVISION`) since it
  is a personal repo; run in f32. Vocab is read from SentencePiece
  `tokenizer.model` (`haas/spm.rs`, byte fallback). Audio over 30 s is cut at
  quiet points (the model was trained on ≤30 s). On FLEURS ja test it beats
  Parakeet-ja by 1.8 pt CER (published: 3.67 vs 5.50 strict); most of its
  benchmark gain is kanji/kana choice (flex/kana CER ≈ Parakeet's). Check with
  `rust-asr haas-run <wav>...` / `rust-asr batch <haas|parakeet> <list.txt>`.
- **DeNA dialogue fine-tunes (JA)** → the same two engines:
  `dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue` (CC-BY-4.0) and
  `dena-ai/Haas-ja-v1.0-dialogue` (Apache-2.0), Parakeet-ja / Haas-ja trained
  further on conversational speech (fillers, backchannels, natural punctuation).
  They are published only as `.nemo`, so `rust-asr/src/nemo.rs` downloads the
  pinned commit once, reads the tar → PyTorch zip → `data.pkl` without Python,
  renames/transposes into the MLX conversions' key layout, streams it to
  `snapshots/<rev>/model.safetensors` (+ tokenizer files), then deletes the
  `.nemo`. A model counts as cached only once converted (`is_converted`). The
  conversion was checked bit-exact against `mlx-community/parakeet-tdt_ctc-0.6b-ja`
  and `mrjnzzz/Haas-ja-v1.0-mlx` by converting their source `.nemo`s
  (`rust-asr nemo-convert <haas|parakeet> <in.nemo> <out_dir>`). Run with
  `rust-asr batch <parakeet-dialogue|haas-dialogue> <list.txt>`. DeNA's
  Nemotron 3.5 streaming fine-tune is a different (cache-aware streaming)
  architecture and is not ported.
- **Cohere Transcribe** (gated, opt-in) → `CohereEngine`, a full-Rust MLX port
  (`mlx-rs` / Apple MLX). Gated checkpoint fetched via `hf-hub` with the HF token.

**Post-processing** also runs in-process: `rust_asr::PostProcessor` holds one of
three full-Rust mlx-rs LLM ports, picked from config.json's `model_type`:
Gemma 4 (`llm/gemma4.rs`, the default E4B), Qwen3.5 (`llm/qwen3_5.rs`) and Qwen3
(`llm/qwen3.rs`) — all 4-bit (quantized_matmul + dequantize; tied lm_head except
Qwen3.6-27B's separate one) and run in **BF16** to match mlx-lm. Checkpoints split
into shards are read via `model.safetensors.index.json`. `ASREngine.postprocess_text` /
`*_postprocess_model` route to it; each model's chat
template is applied manually with thinking off. Models: Gemma 4 E4B (default),
Qwen3.5-4B/2B-4bit and the older Qwen3-8B/4B/1.7B-4bit.

**Notes model** (memo minutes, meeting notes) is chosen separately
(`Settings.notes_model`, `ASREngine::notes_llm`) and favors quality over speed:
**Qwen3.6-27B-4bit** (Qwen3.5 architecture, ~16 GB) by default on Macs with
≥32 GB, else Gemma 4 E4B. Picked on a meeting-notes evaluation (2 synthetic
meetings + 1 real one; mlx-lm, same prompt): Qwen3.6-27B 22/23, Gemma 4
26B-A4B and Qwen3.6-35B-A3B (MoE, not ported) 20, Gemma 4 E4B 17 (it left a
real meeting's notes empty), Qwen3.5-9B 15 (copied the prompt's example),
Gemma 4 12B 12 (repetition loops). ~10–30 s per revision round; the meeting
loads it at start, and it is released after a memo or meeting.

**Claude Code for notes (opt-in, Advanced):** `Settings.notes_claude`
(`{enabled, model}`) sends minutes and meeting notes to the user's local
Claude Code CLI instead (`claude_code.rs`; `ASREngine::notes_llm` returns
`NotesLlm::ClaudeCode`). This breaks offline-only operation, so it is off by
default and only covers notes — dictation, ASR and post-processing stay local.
Each call is `claude -p --output-format json --model <alias> --system-prompt …
--tools "" --strict-mcp-config --safe-mode --setting-sources ""
--no-session-persistence`, run from the temp dir with the transcript on stdin
(never argv, never logged); `is_error` in the JSON result becomes the error.
The CLI is found on PATH, in the installers' usual places, then via the login
shell (Finder-launched apps get a minimal PATH). With it on, meeting rounds run
every 60 s instead of 180 s and a memo's minutes are one call (no 3500-char
parts). Check with `cargo test claude_code_round_trip -- --ignored` and
`ECHO_MEETING_CLAUDE=sonnet` on `meeting_rounds_replay`.

All ports decode through `llm/decode.rs`, which mirrors mlx-lm's `generate_step`
(chunked prefill of all but the last prompt token, argmax over log-probs,
`async_eval`-pipelined decoding), so greedy output matches mlx-lm token for token
— check new ports against `mlx_lm.generate` with `rust-asr ppbatch <cases.json>`.
Prefill chunks are 512 tokens, not mlx-lm's 2048: a chunk is one GPU-lock hold,
and a 2048-token Qwen3.6-27B chunk would stall ASR for ~4 s (512: ~1 s). Compare
against mlx-lm with `prefill_step_size=512`.
It also stops a generation that falls into a repetition loop (3 back-to-back
copies of a ≥16-token block) instead of running to `max_tokens`. Attention layers
use `llm/kv_cache.rs` (preallocated, written in place; sliding-window aware).
Watch dtypes: mlx-rs's `gelu_approximate` uses f32 constants and silently
promotes bf16 to f32 (which cost Gemma ~20% decode speed) — Gemma has its own
bf16 GELU.

**Gemma 4** (E2B/E4B "E" variants only — no MoE / k=v / double-wide MLP):
sliding-window (512) layers alternate with full-attention layers (head_dim 512,
proportional partial RoPE); the last `num_kv_shared_layers` layers reuse the K/V
of the last earlier layer of the same type; per-layer embeddings (PLE) are gated
into every layer; logits are soft-capped. The checkpoint's vision/audio towers
are never loaded (the download is ~5 GB, of which the text model is used).
Chosen over Qwen3.5-4B on Japanese dictation: Qwen3.5-4B left 3 of 7
self-corrections in ("2件、3件", "500いや600ミリ秒"), Gemma 4 E4B fixed all and
was faster (its 262k vocab needs fewer tokens for Japanese).

**Qwen3.5** (`llm/qwen3_5.rs`) is a different architecture from Qwen3
(`llm/qwen3.rs`); `PostProcessor` picks the port from config.json's `model_type`.
Three of every four layers are Gated DeltaNet linear attention (causal depthwise
conv + gated delta-rule state, run as a custom Metal kernel in
`llm/gated_delta.rs` via raw `mlx-sys`); every fourth is gated GQA attention with
partial RoPE. The checkpoint's vision tower is not loaded. Qwen3.5 must not be
run in thinking mode: under our greedy decoding its reasoning trace loops and
never reaches the answer, so minutes and notes use no-think. The same port runs Qwen3.6-27B (the notes model).

With ASR (Whisper/Parakeet/Cohere) and post-processing (Qwen3) all in-process,
the **Python sidecar is no longer needed** for the default experience — it stays
only as an optional fallback for unported ASR models (e.g. Qwen3-ASR).

Note: Whisper uses whisper.cpp's Metal backend while Parakeet/Cohere/Qwen3 use
MLX's; both coexist in-process. All GPU work goes through `rust-asr`'s FIFO
GPU lock (`rust-asr/src/gpu.rs`): concurrent Metal command encoding across the
two backends is unsafe, and MLX does no locking on the process-wide streams
every thread shares (MLX 0.32 streams are thread-affine, so a model loaded on
one thread would otherwise fail on another). ASR holds the lock per chunk, an
LLM generation only per prefill chunk / decode step, and LLM calls run outside
the `ASREngine` mutex on an `Arc<PostProcessor>` — so transcription keeps going
while memo minutes or meeting notes are generated. Cargo tests that run models
still use `--test-threads=1`; `rust-asr/tests/threads.rs` covers the threading.

`ASREngine` in `transcription.rs` dispatches internally: for Whisper/Cohere it
routes `load_model`/`transcribe`/`warmup`/status/cache to the in-process engine;
everything else (VAD, post-processing — and any other ASR model)
still uses the Python sidecar. All call sites (hotkey, commands, meetings)
are unchanged. The Python sidecar is **optional**: if its binary is
missing/empty, `start()` logs a warning and continues — the in-process models
still work. Removes Python-interpreter + import startup for these paths
(~0.7 s vs ~3.1 s spawn→result for Cohere). Qwen3-ASR is **not** ported (it would
need a quantized 28-layer Qwen3 LLM); it's omitted from the picker.

Audio handling: hotkey recordings are at the device's native rate (e.g. 48 kHz);
`read_wav_16k_mono` downmixes + resamples to 16 kHz (rubato) before either engine.

**Build requirement:** both `mlx-rs` (MLX C++ + Metal kernels) and `whisper-rs`
(whisper.cpp + ggml + Metal) compile native code from source. On Xcode 16/26 the
Metal compiler is a separate component: `xcodebuild -downloadComponent
MetalToolchain` (~700 MB, one-time; CI does this in
`.github/workflows/release.yml` before the Tauri build). `mlx-rs` uses
`features = ["metal", "accelerate"]`, `whisper-rs` uses `features = ["metal"]`.

**MLX version:** `mlx-rs` 0.32 / `mlx-sys` 0.6 (MLX 0.32). MLX 0.25 (mlx-rs 0.25)
no longer builds on the Xcode 27 Metal toolchain (`fence.metal`:
`thread_scope_system`). MLX's M5 "NAX" kernels (~3× faster prefill) are only
compiled when the deployment target is ≥ macOS 26.2 (and the SDK is ≥ 26.2), so
the app targets 26.2: `bundle.macOS.minimumSystemVersion` for `tauri build` and
`.cargo/config.toml`'s `MACOSX_DEPLOYMENT_TARGET` for plain cargo builds. MLX
picks NAX at runtime only on M5-class GPUs (`is_nax_available`: GPU gen ≥ 17);
M1–M4 run the regular kernels from the same metallib.

**MLX metallib bundling:** mlx-sys compiles the Metal kernels into `mlx.metallib`
and bakes a build-machine path into the binary as the default `METAL_PATH`
(mlx-sys 0.6: `~/.mlx/lib/<mlx-c source hash>/mlx.metallib`, shared by every
build on the machine; override with `MLX_RS_METAL_PATH`). That path exists on the
build machine (so `tauri dev` and the CI runner work) but **not** on an
installed/distributed app, where MLX would abort
at engine init with `Failed to load the default metallib` — taking the whole app
down on startup (the default model is MLX-backed). To fix this, MLX's runtime
"colocated library" search looks next to the executable, so `mlx.metallib` is
bundled into `Echo.app/Contents/MacOS/`: `scripts/stage-mlx-metallib.sh` runs as
Tauri's `beforeBundleCommand` (after cargo build, before bundling) and copies the
freshly-built metallib to `src-tauri/binaries/{mlx,default}-<triple>.metallib`,
which `bundle.externalBin` in `tauri.conf.json` then places in `Contents/MacOS/`
and signs + notarizes as part of the normal Tauri flow. Applies to both CI and
`tauri:build:signed` since both go through `tauri build`.

### Local macOS Signed Build (Accessibility persistence)

When rebuilding and reinstalling locally, use:

```bash
export APPLE_SIGNING_IDENTITY="Developer ID Application: Your Name (TEAMID)"
npm run tauri:build:signed
```

`tauri:build:signed` fails if the output is ad-hoc signed (`Signature=adhoc`) or uses a cdhash-only designated requirement, because that breaks macOS Accessibility permission continuity across app updates.

### GitHub Actions Release Workflow

Triggered by: `git push origin v*.*.*` tags

Workflow steps (`.github/workflows/release.yml`):
1. **Set up the build** (`.github/actions/setup-build`, shared with `cache.yml`): Node, Rust, the Rust cache, Xcode with the 26.2+ SDK, `xcodebuild -downloadComponent MetalToolchain` (for the `mlx-rs` / `whisper-rs` native builds)
2. **Version Update**: Syncs version in `package.json`, `tauri.conf.json`, `Cargo.toml`
3. **Code Signing**: Imports Apple Developer certificate, signs app
4. **Notarization**: Submits to Apple for notarization
5. **Release Upload**: Uploads signed DMG and app bundle to GitHub Release

**Rust cache:** a cache saved by a tag can't be read by the next tag, so tags only restore it.
`.github/workflows/cache.yml` saves it from main: on pushes that change the dependencies, and twice a
week (GitHub evicts caches unread for 7 days). Without it a release compiles MLX and whisper.cpp from
scratch (~19 of ~21 minutes). Change the toolchain setup only in `setup-build`, or the two workflows'
cache keys stop matching.

There is no Python build step — the ASR + post-processing engines are compiled
into the app binary (native MLX/whisper.cpp via `rust-asr`).

Required secrets:
- `APPLE_CERTIFICATE` / `APPLE_CERTIFICATE_PASSWORD`
- `APPLE_SIGNING_IDENTITY`
- `APPLE_ID` / `APPLE_PASSWORD` / `APPLE_TEAM_ID`
- `TAURI_SIGNING_PRIVATE_KEY` / `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` (auto-update signing; set by `scripts/setup-updater-key.sh`)

### Auto-Update (`update.rs`)

Tagged releases also carry `Echo.app.tar.gz` (signed with the updater key; CI
passes `createUpdaterArtifacts` only there, so local builds need no key) and
`latest.json`. The app in `/Applications` (only there — not dev builds or the
dmg) checks `releases/latest/download/latest.json` 1 min after launch and every
6 h via `tauri-plugin-updater`, installs a newer version into the bundle in the
background, and shows a "Restart now" banner. The user can also check now: the tray's "アップデートを確認…"
(answered with a notice) and Settings → About (`check_for_update`). `CHECKING` serializes checks, so the periodic
and the manual one never download twice, and a check after an install reports the version already waiting. It restarts by itself only when
quiet: 2 min without keyboard/mouse input, 2 min without talk heard by meeting
standby (`standby::seconds_since_talk`), and no dictation, meeting, or memo
still transcribing/summarizing. The relaunch waits for the old process
to exit before `open`ing the bundle (no overlap on the hotkey or the DB). At startup `note_version` compares the
version with the last run's; a newer one (`just_updated`) gets a notice that opens the changelog.
The CI build fails if `plugins.updater.pubkey`
is empty. The private key lives at `~/.tauri/echo.key` (password in the
keychain item "echo updater signing key") — **losing it means installed copies
can no longer auto-update**; back it up.

## Development Notes

- When modifying transcription flow, check both `hotkey.rs` (for hotkey-triggered) and `useTranscription.ts` (for manual)
- Temporary audio files are created in system temp directory and cleaned up after transcription
- ASR/post-processing engines live in `rust-asr/` (a path dependency of `src-tauri`); `transcription.rs` dispatches to them by model id
- When adding an ASR model, implement it in `rust-asr/` + route it in `transcription.rs`, then update `src/lib/models.ts` (MODEL_ORDER/MODEL_SIZES)
- After changing `rust-asr/` engine code, rebuild the app (`npm run tauri:dev`); the crate is a path dependency compiled into the binary
- Post-processor defaults to Gemma 4 E4B (4-bit) in no-think mode; `rust-asr chat <system_file> <user_file> [model] [max_tokens]` and `rust-asr ppbatch <cases.json> [model]` run it from the CLI and log prompt tokens, time to first token and decode tok/s
- Custom prompts are stored as `null` when they match the default to simplify version upgrades
- Active app detection happens on hotkey press, providing context for both ASR and post-processing
- Before a Rust build, check `du -sh src-tauri/target` (`src-tauri` and `rust-asr` share this directory). Cargo never removes stale artifacts, so if it is over 15 GB, run `cargo clean` in `src-tauri/` first, then build. A clean debug build takes ~5 min. Delete a leftover `rust-asr/target` too; it is no longer used

### Live Capture Notes (meetings, standby)

- The audio thread must never block on ASR: frames go cpal callback → bounded(256) channel → audio thread, and chunks go audio thread → unbounded channel → ASR worker
- Chunking constants (4–15 s, pause = 0.5 s at 18 dB below speech, or in a noisy room in the lowest 40% between the noise floor and speech, −55 dBFS silence, prominence of 15 dB over the 30 s noise floor) live in `live.rs` and are shared with meetings
- No temp WAV files: chunks go to `transcribe_samples` from memory
- Check changes with `cargo test live_end_to_end -- --ignored --nocapture` against a two-track recording (see the test's doc comment)
