# 会議同伴モード（Meeting Companion）

マイク（自分）+ システム音声（Zoom/Meet などの相手）をリアルタイムに書き起こし、3 分おき（60 秒オーバーラップ）に
決定事項 / ネクストアクション / 残論点を LLM で差分更新（追加・更新・削除）する。会議中の手編集はしない。

## 設計
- システム音声: Core Audio Process Tap（macOS 14.2+、`CATapDescription` global tap + private aggregate device）
  → `FrameAccumulator` で 16 kHz mono。権限は `NSAudioCaptureUsageDescription`。失敗時はマイクのみで続行（warning 表示）
- チャンク化: ソースごと。VAD なし（メモの教訓）。≥4 s で末尾 0.5 s が間なら切る / 15 s で最も静かな点で切る。
  ほぼ無音（全フレーム < -55 dBFS）は ASR しない
- ASR: 1 本のワーカー、チャンクごとに engine lock。話者ラベル 自分 / 相手
- エコー除去: 自分チャンクの時間帯に相手側が鳴っていたら、相手側の書き起こしが追いつくまで保留し、
  文字 bigram の包含率 ≥ 0.6 なら捨てる
- 議事メモ: モデルは `Facts:`（新しい発話の事実列挙）→ `Notes:`（ID 付きで全項目を書き直し、新規は `[new]`）を出力。
  コードが差分（追加・更新・種別移動・削除）を計算。入力 = 現在の項目 + 書き起こし窓（前回反映済みの 60 s は文脈扱い）。停止時に最終ラウンド
- 無音・雑音ゲート: チャンクが「直近 30 s の雑音床 +15 dB を 160 ms 以上」なら ASR、そうでなければ Silero VAD が音声と判定したときだけ ASR
- 保存: memos 行（ミックス WAV、話者付き書き起こし、項目を Markdown 化した議事録）

## コマンド / イベント契約
- `start_meeting() -> MeetingSnapshot` / `stop_meeting() -> MeetingSnapshot`（停止後は finalizing → done）
- `get_meeting_snapshot() -> MeetingSnapshot | null` / `get_meeting_status() -> MeetingStatus | null`（200 ms ポーリング）
- `open_meeting_window()`
- events: `meeting-line` (MeetingLine), `meeting-items` ({items, round}), `meeting-state` ({phase, memo_id, error, warning})

## タスク
- [x] `system_audio.rs`: Process Tap キャプチャ + ignored 実機テスト（afplay の音を取得、peak 0.157）
- [x] `meeting.rs`: Chunker / 雑音ゲート / エコー判定 / ノート解析・差分化 / 窓選択 / Markdown 化（単体テスト 10 件）
- [x] `meeting.rs`: セッション（音声スレッド・ASR ワーカー・議事メモスレッド・停止処理・memo 保存）
- [x] commands + AppState + Info.plist + capabilities + tauri.conf（meeting ウィンドウ）
- [x] フロント: `meeting.html` / `MeetingApp.tsx` / `useMeeting.ts` / tauri.ts / メイン画面のカード
- [x] 検証: cargo test（56 件）、TTS 合成会議 2 本 × Parakeet / Whisper で E2E（`meeting_end_to_end`）
- [ ] アプリ実機での通し確認（ウィンドウ操作、権限ダイアログ、イベント、memo 保存）— 未実施

## 検証結果（合成会議: `say` で 2 話者・2 トラック、30 s ごとにラウンド）
- 差分命令方式（ADD/UPDATE/DELETE）は Gemma 4 E4B では不安定: 訂正を別項目に書く、関係ない項目を DELETE、
  ADD の書式崩れで項目が消える → 「全項目を ID 付きで書き直し → コードで差分」に変更して解消
- s1（日付変更・担当交代・論点の決着・撤回）: Parakeet で最終状態が期待どおり 5/5
- s2（画面を見た上での口頭訂正「火曜ではなく水曜」・保留→決定・不採用）: 両エンジンで決定 4 件・訂正とも反映
- 雑音のみのマイク（-50 dBFS）: ゲート前は Whisper が「ご視聴ありがとうございました」を 15 行、Parakeet が「うん。」を 15 行
  → ゲート後 0 行。同じ雑音に発話を重ねても自分の発話は全件残る（両エンジン・両シナリオ）
- スピーカー漏れ（ヘッドホンなし、-10 dB）: 相手だけのチャンクは除去できるが、自分の発話と同じチャンクに混ざった分は残る

## 不具合: 議事メモ更新で "There is no Stream(cpu, 0) in current thread"
- 原因: MLX 0.32 からストリームがスレッド固有。重みは遅延ロードなので、あるスレッドでロードしたモデルを
  別スレッドで初めて評価すると失敗する。後処理 LLM は起動時にメインスレッドでロードされ、会議の議事メモスレッドで失敗
  （ボイスメモの議事録スレッド、Parakeet/Cohere を別スレッドで使う経路にも同じ潜在バグ。MLX 0.32 移行時から）
- 対策: `rust-asr/src/streams.rs`。公開エントリポイントの先頭で、呼び出しスレッドの既定ストリームを
  プロセス共通の `mlx_stream_new_thread_unsafe` ストリームに向ける（呼び出しは ASREngine の mutex で直列化済み）
- 検証: `rust-asr/tests/threads.rs`（ロードと実行を別スレッド、LLM と Parakeet）が修正前に同じエラーで失敗 → 修正後に成功。
  デコード速度は 43.2 tok/s で変化なし、既存テスト全件成功

## LLM 実行中も書き起こしを止めない + 議事録用 LLM の別設定
- 原因: ASR と LLM が `ASREngine` の mutex を共有し、LLM は生成の間ずっと保持していた
- `rust-asr/src/gpu.rs`: GPU 作業を通す FIFO チケットロック（std の Mutex は macOS で不公平で、
  デコードループが取り直し続けて ASR が 8.6 s 待たされた）。ASR はチャンク単位、LLM は prefill チャンク / デコード 1 ステップ単位で保持
- `ASREngine`: LLM を `Arc<PostProcessor>` のマップで保持し、生成はエンジンの mutex 外で実行。
  ダウンロードを含むロードも mutex 外。ディクテーション整形・履歴要約も同様
- 議事録 / 会議メモ用 LLM を別設定に（`Settings.notes_model`、設定画面「Minutes & Meeting Notes」）。
  選択時に未ダウンロードなら取得。メモ・会議の終了後、ディクテーションと別モデルなら解放
- 検証: `rust-asr/tests/threads.rs`（LLM 生成中の Parakeet 92 ms / 単独 67 ms、Whisper 遅延なし、出力は単独実行と一致）、
  `transcription_continues_during_notes_llm`（エンジン mutex 経由で生成中にチャンク 4 本、最遅 0.40 s）、既存テスト全件

## 議事メモ用 LLM: Qwen3.6-27B を採用（2026-10-29）
- 実機テストで議事メモが空: Gemma 4 E4B が Facts に事実を挙げつつ、空の Notes をそのまま写していた
  （「ネクストアクションとしては…」と明言しても空）
- 評価: 合成会議 2 本 + 実会議 1 本、mlx-lm・同一プロンプト・同一ラウンド。チェック 23 項目
  | モデル | 合計 | 1 ラウンド | サイズ |
  |---|---|---|---|
  | Gemma 4 E4B | 17（実会議 空） | 1–5 s | 5 GB |
  | Qwen3.5-9B | 15（例示の項目を混入） | 3–11 s | 6 GB |
  | Gemma 4 12B | 12（繰り返しループ） | 97 s | 7 GB |
  | Gemma 4 26B-A4B (MoE) | 20 | 2–5 s | 15 GB |
  | Qwen3.6-35B-A3B (MoE) | 20 | 3–5 s | 20 GB |
  | **Qwen3.6-27B** | **22** → プロンプト調整後 23 | 9–28 s | 16 GB |
- 実装: シャード読み込み（index.json）、Qwen3.5 ポートの非共有 lm_head、議事録専用モデル一覧、
  RAM 32 GB 以上で既定 27B、会議開始時に事前ロード。prefill チャンク 2048 → 512（27B で ASR 待ち 4.3 s → 2.1 s）
- Rust ポートは mlx-lm と s1/s2 で最終状態一致、実会議は表現差 2 か所のみ
- プロンプト調整: 合意した日程は DECISION / ラベルに「さん」を付けない / 決着した結果自体を DECISION に残す
- 候補 4 モデル（約 48 GB）は削除済み

## 議事メモに「主に話されたこと」セクション（v0.11.0）
- 背景: 決定・アクション・論点が出ない会議では議事メモが空になりやすい
- [x] TOPIC セクション（ID `T`、主題ごとに 1–2 文で要点、続く話題は同じ ID を書き換え、決着しても消さない）を先頭に追加
- [x] プロンプト例に「決まらなかった別件の話題」を追加、出力上限 1536 → 2048 tokens
- [x] UI / Markdown 議事録 / 型に反映、単体テスト更新
- 結果（Qwen3.6-27B、Rust replay）: 実会議 real1 は TOPIC 2 件 + 決定 1 + アクション 2 + 論点 1（以前の E4B では空）。
  s1 / s2 は既存の決定・アクション・論点を維持したまま TOPIC 3 / 5 件。1 ラウンド 26–73 s（出力が増えた分遅く、更新間隔 180 s には収まる）

## 既知の制約 / 残課題
- 27B は常駐 ~16 GB。32 GB 機ではディクテーション用 E4B・ASR と合わせて ~22 GB、Zoom やブラウザが重いとスワップの恐れ
- 27B でも細部の揺れはある（完了したタスクが残る、「自分さん」表記）
- 議事メモ更新の精度は Gemma 4 E4B で揺れる（決着した論点を移動せず新規の決定として足し、論点が残ることがある）
- 自分の発話と混ざったエコーは除去できない（ヘッドホン推奨。根本対策は macOS の Voice Processing によるエコーキャンセル）
- 会議中に出力デバイスを切り替えた場合の Process Tap の挙動は未確認
- 1 ラウンド目（項目ゼロ）では論点の拾いが控えめ。後続ラウンドで補われる
- 相手側は話者分離なし（全員「相手」）

## 2026-11-12: Local transcription API
- [x] memo chunking → reusable `transcribe_chunked` (file + in-memory)
- [x] `local_api.rs`: axum on 127.0.0.1, Bearer token, OpenAI-compatible endpoint, /health
- [x] Settings (`local_api`), commands `get_local_api` / `set_local_api`, start at launch
- [x] Settings UI (`LocalApiSection.tsx`)
- [x] E2E with Parakeet and Whisper while another thread holds the engine lock
### Review
- Whisper, 53 s m4a: API 4.9 s; concurrent "dictation" waited ≤ 1.1 s (one chunk)
- Not yet checked in the running app UI (installed Echo was running; avoided a second instance)

## 2026-11-12: Realtime (WebSocket) streaming on the local API
- [x] `PartialDecoder` takes a callback (hotkey emits `hotkey-partial` through it); drains queued frames per tick
- [x] `FrameAccumulator::flush` so a commit keeps the last few ms
- [x] `local_api/realtime.rs`: OpenAI Realtime transcription events + `echo.transcription.draft`, binary PCM
- [x] Auth: subprotocol token; requests with `Origin` refused
- [x] E2E (`realtime_end_to_end`) with Parakeet and Whisper while dictation holds the engine
### Review
- Parakeet, 53 s streamed at 4×: 79 drafts, 7 deltas before commit, completed 137 ms after commit; dictation waited ≤ 71 ms
- Whisper: no drafts (as with the hotkey), whole turn at commit (4.9 s); dictation waited ≤ 0.7 s
- Burst upload (7 s at once): final 0.98 s → 0.25 s after the drain change
- Still not checked in the running app UI

# Meeting standby (auto-detect conversations) — 2026-11-13

- [x] live.rs: `Inputs` gains a backlog + `next_frame()` (fair when both channels are backed up); audio_loop uses it
- [x] standby.rs: captures + 5 min ring + talk detector (Silero VAD or sustained +12 dB over the floor); hands captures to a meeting
- [x] meeting.rs: `start_with(Handoff)` (preroll, backdated memo, notice), auto-stop after 3 min without lines, resume standby when done
- [x] commands/settings: `meeting_standby`, get/set commands, pause around manual meetings, restart on device change, updater waits
- [x] frontend: toggle + status in MeetingCard, notice banner in meeting window
- [x] tests: detector, ring, prominence, handoff contiguity; `standby_replay` over real recordings
- [x] first notes round right after the buffered audio is transcribed (`Shared::caught_up`)
- [ ] in-app check: talk 3+ min near the mic with standby on (needs a person)

## Review
- Silero heard ~0% of two real meetings on the user's mic → added prominence fallback, calibrated on 5 talk sections
  (120 s floor window, p5, +12 dB, runs ≥ 4 frames, 10% share, 14/18 buckets)
- Replay: continuous-talk composites fire exactly 3:00 after talk starts, recording from 10 s before;
  meetings with a 90 s pause and two memos 90 s apart don't fire
- 2026-11-13 follow-up: system audio alone must never start a meeting (watching a recorded MTG).
  Added `MIN_MIC_SHARE` (user ≥ 27 s of the 3 min). `standby_playback`: playback with speaker echo −20…−3 dB → mic 0 s,
  no meeting; playback + 1.5 s remarks every 20 s → none; a turn-taking call → meeting at 3.5–4.6 min, from 10 s before
- 2026-11-14 catch-up (Haas-ja, M5, release, `standby_catch_up`): 190 s buffered → transcribed in 1.7–2.2 s, first line
  after 0.1 s. The first notes round now runs once that is done instead of 3 min (1 min with Claude Code) after the start;
  `caught_up_once_buffered_audio_is_transcribed` fails without the ASR-idle check (1 of 13 buffered lines ready)

# Remove always-on logging and the voice memo recorder (2026-11-15)
Meeting standby replaces always-on; meetings cover voice memos (both land in the memos list).
- [x] Rust: delete `continuous.rs`, `export.rs`, history/summarize commands, transcription-history DB fns
      (keep the tables on disk: no DROP, existing data untouched)
- [x] mic-busy flag for standby moves into `standby.rs` (dictation only); drop meeting/memo mutes and live.rs's mute hook
- [x] update.rs: drop `seconds_since_sound` and `resume_listening`
- [x] voice memo recorder: drop `MemoRecorder` + start/stop/status commands; keep list, modal, reprocess
- [x] frontend: Log tab, float hover panel/ambient states, summary prompt, Clear history, Voice Memo card
- [x] echo-cli: delete (broken since python-engine went away); add `scripts/echo-transcribe` (Local API)
- [x] docs: CLAUDE.md, README, docs/index.html
- [x] verify: cargo test, tsc/vite build
- [x] app smoke test (signed release build, run from target/): hotkey, meeting, standby, Meetings tab — user

## Review
- cargo test --lib: 63 passed, 13 ignored (was 76 + removed history/export/recorder/mute tests)
- live_end_to_end / meeting_end_to_end on a synthetic two-track `say` conversation (34 s): both sides
  transcribed, 3 notes rounds + minutes with Gemma E4B
- scripts/echo-transcribe against the running app: wav + m4a, text and json, multi-file, bad port → exit 1
- every frontend `invoke("…")` (58) is a registered command; tsc + vite build clean
- Kept: `transcriptions` table on disk (not dropped, no longer created), `resume_listening` store key unused
- Gotcha: `say -v Otoya/Reed` writes a 0.01 s file with exit 0 when the voice isn't downloaded — check durations

# Meeting detection length as an Advanced setting (2026-11-16)
- [x] `meeting_standby_seconds` (60–240 s, 10 s steps; default 180) + `set_meeting_standby_seconds`
- [x] detector `Window` scales talk / mic bucket counts with the length; live standby picks a change up per bucket
- [x] Settings → Meeting Detection (1–4 min, 30 s steps); Meeting card text follows the setting
- [x] tests: window scaling, 1-min detection, 1 min of system audio alone is not a meeting; replay `ECHO_STANDBY_SECONDS`

## Review
- Synthetic in-person conversation (`say`, talk from 20 s): 1 min → 80 s, 2 min → 140 s, 3 min → 200 s, all recorded from 10 s;
  45 s of talk with the 1-min setting → no meeting
- `sounds_load_and_play` failed on main too (NSSound play returns NO with no usable audio output) → now checks decoding only

# 会議モード 書き起こし中のプロファイル (2026-12-28)
- [x] 測定用ハーネス `scripts/meeting-profile/`（製品の `live.rs` を取り込む。製品コードは未変更）
- [x] 区切り方の比較（Haas / Parakeet / Whisper）、電力・CPU・GPU・メモリ、会議ウィンドウ、実録音での確認（集計値のみ）
- [x] 報告書 `docs/meeting-transcribe-profile.md`
- [x] 提案の採否 → 1〜3 を採用（bf16・チャンク長・下書き表示は対象外）

# 会議モード 書き起こしの改善 1〜3 (2026-12-29)
- [x] 1: 間のしきい値を雑音床に追従（`pause_threshold`）+ テスト
- [x] 2: マイクがスピーカーの音を拾っているときだけ保留（`EchoDetector`）+ テスト
- [x] 3: レベルメーターを transform に（遷移なし）
- [x] 既存テスト・ビルド、同じ方法で前後を再測定、報告書に追記
- [x] 雑音・エコーでの悪化を修正: 長い間の後で分ける / 話者の交代で分ける / 発話直後の雑音ゲートを緩める + テスト
- [x] 全条件・別の会議 12 本・実録音（雑音とエコーを追加）で前後を再測定
- [ ] 残る弱点: 雑音と同じくらい小さいエコーは ASR が崩して読み、消せないことがある
- [ ] 手での確認（報告書「手で確認が必要なこと」）
