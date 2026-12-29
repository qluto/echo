"""Make a synthetic two-track Japanese meeting with `say` (offline, macOS voices).

usage: uv run --no-project --with numpy python make_meeting.py <out_dir> [snr_db] [key=value]...
  held-out sets: script=2 me=<voice> others=<voice> noise=pink|swell|fan seed=7 rt=0.5 echo_rt=0 (reverb on the echo) echo=-12 echo_ms=60

With snr_db the tracks are degraded: the mic gets room reverb (RT60 0.5 s) and
pink noise that far below the speech level; the other side is band-limited to
300-3400 Hz with noise 6 dB lower than the mic's.

Writes me.wav / others.wav / me_echo.wav (16 kHz mono) and ref.json: every
utterance's source, text and true speech start/end (silence trimmed).
Deterministic: same voices + same script = same timeline.
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import wave

SR = 16000
VOICE = {"me": ("Kyoko", 200), "others": ("Reed (Japanese (Japan))", 200)}
# (speaker, gap in seconds after the previous utterance ends; negative = overlap, text)
SCRIPT = [
 ("others", 1.0, "おはようございます。それでは定例会議を始めます。今日の議題は三つです。新しい予約システムの進み具合、来月の展示会の準備、それから問い合わせ対応の体制についてです。"),
 ("me", 0.5, "おはようございます。よろしくお願いします。"),
 ("others", 0.6, "まず予約システムですが、先週の金曜日に結合テストが終わりました。"),
 ("me", -0.5, "はい。"),
 ("others", 0.4, "不具合は全部で十二件見つかりまして、そのうち九件は修正が終わっています。残りの三件は、決済画面の表示が崩れる問題と、通知メールが二重に届く問題と、管理画面の検索が遅い問題です。"),
 ("me", 0.8, "検索が遅いというのは、どのくらいかかっているんですか。"),
 ("others", 0.7, "データが一万件を超えると、結果が出るまでに八秒くらいかかります。"),
 ("me", 0.6, "それはちょっと厳しいですね。索引を張り直せば改善しそうですか。"),
 ("others", 0.9, "はい、昨日試したところ、一秒以内に収まりました。ただ、書き込みが少し遅くなるので、影響を確認しているところです。"),
 ("me", 0.4, "なるほど。"),
 ("me", 1.2, "では、検索の修正は水曜日までに確認を終えて、木曜日に検証環境へ反映する、という流れでお願いできますか。"),
 ("others", 0.5, "わかりました。水曜日までに確認します。"),
 ("others", 2.5, "次に展示会の準備です。会場の図面が届きまして、私たちの区画は入り口から入って右側の奥になります。広さは去年の一点五倍ありますので、体験コーナーを二つ置けると思います、一つは予約システムの実演で、もう一つはまだ決まっていないんですが、候補としては音声入力の体験と、チャットの自動応答の体験が挙がっていて、どちらにするかを今週中に決めないと、機材の手配が間に合わなくなってしまうので、できれば今日ここで方向性だけでも決めておきたいと考えています。"),
 ("me", 0.8, "そうですね。会場は結構うるさいと思うので、音声入力は難しいんじゃないでしょうか。"),
 ("others", 0.5, "確かに、去年も隣の区画の音がかなり大きかったです。"),
 ("me", 0.5, "チャットの自動応答なら、画面が二台あれば見せられますし、説明員も一人で足ります。私はそちらがいいと思います。"),
 ("others", 0.7, "では自動応答の体験にしましょう。機材は画面を二台と、小型のパソコンを二台借ります。"),
 ("me", 0.4, "はい。"),
 ("others", 1.0, "費用なんですが、見積もりだと十八万円くらいです。予算は二十万円なので、収まる見込みです。"),
 ("me", 0.6, "わかりました。見積書は私のほうで確認して、明日の午前中に承認を回しておきます。"),
 ("others", 0.6, "ありがとうございます。"),
 ("me", 1.5, "あと、配布する資料なんですけど、去年は紙の冊子を五百部刷って、結局二百部くらい余ってしまったんですよね、なので今年は冊子を三百部に減らして、その代わりに二次元コードを載せた名刺サイズのカードを用意して、詳しい内容は特設ページで見てもらう形にしたいと思っているんですが、特設ページの原稿がまだ半分くらいしかできていないので、広報の佐藤さんに手伝ってもらえないか相談しようと思っています。"),
 ("others", 0.7, "いいと思います。カードのデザインはいつごろ固まりますか。"),
 ("me", 0.6, "来週の火曜日、いや、水曜日には出せると思います。"),
 ("others", 0.5, "了解です。印刷に一週間かかるので、それなら間に合います。"),
 ("others", 3.5, "最後に問い合わせ対応の体制です。先月の問い合わせは三百四十件で、前の月より二割増えました。"),
 ("me", -0.8, "うん。"),
 ("others", 0.5, "特に多かったのが、パスワードの再設定と、領収書の発行に関する質問です。この二つだけで全体の四割を占めています。"),
 ("me", 0.7, "パスワードの再設定は、画面の案内がわかりにくいという話が前からありましたよね。"),
 ("others", 0.5, "そうなんです。案内の文章を直すだけでも、かなり減ると思います。"),
 ("me", 0.6, "じゃあ文章の見直しは私が今週中にやります。領収書のほうは、よくある質問のページに手順を載せるのはどうでしょう。"),
 ("others", 0.8, "それは賛成です。手順の下書きは高橋さんが作ってくれているので、私から確認しておきます。"),
 ("me", 0.4, "お願いします。"),
 ("others", 1.8, "もう一つ相談なんですが、電話の受付時間を短くする案が出ています。今は朝九時から夜七時までなんですけど、夕方五時以降の電話は一日に二件くらいしかなくて、そのために二人が残っている状態なので、受付を五時までにして、その後はメールとチャットだけにできないかという提案です。"),
 ("me", 0.9, "うーん、それは少し慎重に考えたいですね。夕方に電話してくるのは、お店を経営している方が多いはずなので、件数は少なくても大事なお客様だと思うんです。"),
 ("others", 0.6, "ああ、なるほど。"),
 ("me", 0.4, "まずは二週間分の通話記録を見て、どんなお客様がどんな用件でかけてきているかを調べてから、改めて判断しませんか。"),
 ("others", 0.6, "わかりました。では、この件は保留にして、通話記録を集計したうえで、次回の定例でもう一度話しましょう。"),
 ("me", 0.5, "はい、それでお願いします。集計は誰が担当しますか。"),
 ("others", 0.7, "私がやります。来週の月曜日までに共有します。"),
 ("me", 2.0, "ありがとうございます。では今日決まったことを確認します。検索の修正は水曜日までに確認して木曜日に反映、展示会の体験コーナーは自動応答、冊子は三百部、電話の受付時間は保留、ということでよろしいですか。"),
 ("others", 0.6, "はい、大丈夫です。"),
 ("others", 0.8, "次回は来週の同じ時間で、場所は第二会議室に変わりますので、ご注意ください。"),
 ("me", 0.4, "了解しました。お疲れさまでした。"),
 ("others", 0.3, "お疲れさまでした。"),
]

def say(voice, rate, text, tmp):
    p = os.path.join(tmp, "u.wav")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", p, f"--data-format=LEI16@{SR}", text], check=True)
    with wave.open(p) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    loud = np.flatnonzero(np.abs(x) > 0.005)
    return x[loud[0]: loud[-1] + 1]

def pink(n, db, rng):
    f = np.fft.rfft(rng.standard_normal(n))
    f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
    x = np.fft.irfft(f, n)
    return (x / np.sqrt((x**2).mean()) * 10 ** (db / 20)).astype(np.float32)

def level(x, db):
    """Scale so the loud part (90th percentile 32 ms frame) sits at `db` dBFS."""
    fr = x[: len(x) // 512 * 512].reshape(-1, 512)
    return x * 10 ** ((db - 20 * np.log10(np.percentile(np.sqrt((fr**2).mean(1)), 90))) / 20)

def swell(n, db, rng):
    """Pink noise whose level wanders by about ±5 dB over seconds (a cafe, traffic)."""
    k = np.interp(np.arange(n), np.arange(0, n + SR, SR), rng.normal(0, 3.5, n // SR + 2)[: len(np.arange(0, n + SR, SR))])
    x = pink(n, 0, rng) * 10 ** (k / 20)
    return (x / np.sqrt((x**2).mean()) * 10 ** (db / 20)).astype(np.float32)

def fan(n, db, rng):
    """Air conditioning: low rumble and a hum."""
    f = np.fft.rfft(rng.standard_normal(n)); hz = np.fft.rfftfreq(n, 1 / SR)
    x = np.fft.irfft(f / np.maximum(hz, 40), n)
    x = x / x.std() + 0.5 * np.sin(2 * np.pi * 120 * np.arange(n) / SR)
    return (x / np.sqrt((x**2).mean()) * 10 ** (db / 20)).astype(np.float32)

NOISE = {"pink": pink, "swell": swell, "fan": fan}

def reverb(x, rt, rng):
    m = int(rt * SR); t = np.arange(m) / SR
    rir = rng.standard_normal(m) * 10 ** (-3 * t / rt) * 0.02  # direct-to-reverb about +4 dB at 0.5 s
    rir[0] = 1
    k = len(x) + m
    return np.fft.irfft(np.fft.rfft(x, k) * np.fft.rfft(rir, k), k)[: len(x)].astype(np.float32)

def degrade(x, speech_db, snr, rng, phone, noise=pink, rt=0.5):
    if phone:
        f = np.fft.rfft(x); hz = np.fft.rfftfreq(len(x), 1 / SR)
        f[(hz < 300) | (hz > 3400)] = 0
        return np.fft.irfft(f, len(x)).astype(np.float32) + noise(len(x), speech_db - snr - 6, rng)
    return reverb(x, rt, rng) + noise(len(x), speech_db - snr, rng)

def write(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())

def main(out, *args):
    o = dict(a.split("=") for a in args if "=" in a)
    snr = next((a for a in args if "=" not in a), None)
    global SCRIPT
    if o.get("script") == "2": from script2 import SCRIPT
    voice = {s: (o.get(s, v), rate) for s, (v, rate) in VOICE.items()}
    noise_of, rt = NOISE[o.get("noise", "pink")], float(o.get("rt", 0.5))
    os.makedirs(out, exist_ok=True)
    utts, t = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for spk, gap, text in SCRIPT:
            x = level(say(*voice[spk], text, tmp), -24 if spk == "me" else -20)
            start = max(0.0, t + gap)
            utts.append((spk, start, x, text))
            t = max(t, start + len(x) / SR)
    n = int((t + 3) * SR)
    rng = np.random.default_rng(int(o.get("seed", 7)))
    track = {"me": np.zeros(n, np.float32), "others": np.zeros(n, np.float32)}
    ref = []
    for spk, start, x, text in utts:
        i = int(start * SR)
        track[spk][i: i + len(x)] += x
        ref.append({"source": spk, "start": round(start, 3), "end": round(start + len(x) / SR, 3), "text": text})
    if snr is not None:
        track["me"] = degrade(track["me"], -24, float(snr), rng, False, noise_of, rt)
        track["others"] = degrade(track["others"], -20, float(snr), rng, True, noise_of)
    noise = pink(n, -58, rng)  # a quiet room; the other side is digital silence between turns
    write(f"{out}/me.wav", track["me"] + noise)
    write(f"{out}/others.wav", track["others"])
    echo = np.concatenate([np.zeros(int(float(o.get("echo_ms", 60)) / 1e3 * SR), np.float32), track["others"]])[:n] * 10 ** (float(o.get("echo", -12)) / 20)
    if float(o.get("echo_rt", 0)): echo = reverb(echo, float(o["echo_rt"]), rng)
    write(f"{out}/me_echo.wav", track["me"] + noise + echo)
    json.dump(ref, open(f"{out}/ref.json", "w"), ensure_ascii=False, indent=1)
    sp = {s: sum(r["end"] - r["start"] for r in ref if r["source"] == s) for s in track}
    print(f"{n/SR:.1f}s, {len(ref)} utterances, speech me {sp['me']:.0f}s others {sp['others']:.0f}s")

main(*sys.argv[1:])
