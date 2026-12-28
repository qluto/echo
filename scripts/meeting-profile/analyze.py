"""Accuracy and latency of replay runs.

usage: uv run --no-project --with rapidfuzz --with pykakasi python analyze.py <ref.json> <run.jsonl>...

CER: all of a track's lines joined, against its reference, on the *reading*
(kana) with punctuation dropped and digits spelled out, so 「三つ」/「3つ」 and
kanji/kana choices don't count as errors. `raw` is the same without readings.

Latency, over every 0.1 s of reference speech: when the line covering that
instant was on screen minus the instant (`speech`), and the same for the last
instant of each utterance (`end`: how long after a speaker stops the text is
complete). speed=0 runs use stream time: a chunk is available when it was cut,
one worker handles them in order at its measured VAD + ASR time.
"""
import json, re, sys, unicodedata
import numpy as np
import pykakasi
from rapidfuzz.distance import Levenshtein

kks = pykakasi.kakasi()
D = "〇一二三四五六七八九"
def spell(n):
    n = int(n)
    if n == 0: return "ゼロ"
    out = ""
    for unit, name in ((10000, "万"), (1000, "千"), (100, "百"), (10, "十")):
        q, n = divmod(n, unit)
        if q: out += (spell(q) if unit == 10000 else (D[q] if q > 1 else "")) + name
    return out + (D[n] if n else "")
def raw(t):
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"\d+", lambda m: spell(m[0]), re.sub(r"(?<=\d),(?=\d)", "", t))
    return "".join(c for c in t.lower() if c.isalnum())
def kana(t):
    return "".join(w["hira"] for w in kks.convert(raw(t)))
def cer(ref, hyp):
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))

def load(path):
    recs = [json.loads(l) for l in open(path)]
    chunks = [r for r in recs if "chunk" in r]
    lines = [r for r in recs if "line" in r]
    return chunks, lines, next(r for r in recs if r.get("summary"))

def shown_times(chunks, lines, summary):
    if summary["opts"].get("speed", "1") != "0":
        return [l["shown"] for l in lines]
    free, done = 0.0, []
    for c in chunks:
        free = max(free, c["cut"]) + (c.get("vad_ms", 0) + c.get("asr_ms", 0)) / 1e3
        done.append(free)
    return [done[l["after_chunk"]] for l in lines]

def measure(ref, path):
    chunks, lines, s = load(path)
    shown = shown_times(chunks, lines, s)
    end = s["audio_s"]
    ref = [r for r in ref if r["end"] <= end]
    m = {"path": path, "opts": s["opts"], "summary": s}
    err = tot = err_r = tot_r = 0
    for src in ("me", "others"):
        r = "".join(x["text"] for x in ref if x["source"] == src)
        h = "".join(l["line"] for l in sorted((l for l in lines if l["source"] == src), key=lambda l: l["start"]))
        a, b = kana(r), kana(h)
        m[f"cer_{src}"] = cer(a, b)
        err += Levenshtein.distance(a, b); tot += len(a)
        err_r += Levenshtein.distance(raw(r), raw(h)); tot_r += len(raw(r))
    m["cer"], m["cer_raw"] = err / tot, err_r / tot_r
    lat = {"speech": [], "end": [], "speech_me": [], "speech_others": [], "end_me": [], "end_others": []}
    lost = n = 0
    for u in ref:
        mine = [(l["start"], l["end"], t) for l, t in zip(lines, shown) if l["source"] == u["source"]]
        for t in np.append(np.arange(u["start"], u["end"], 0.1), u["end"] - 0.02):
            hit = [w for a, b, w in mine if a <= t < b]
            n += 1
            if not hit: lost += 1; continue
            lat["speech"].append(hit[0] - t); lat["speech_" + u["source"]].append(hit[0] - t)
            if t == u["end"] - 0.02:
                lat["end"].append(hit[0] - t); lat["end_" + u["source"]].append(hit[0] - t)
    m["lost"] = lost / n
    for k, v in lat.items():
        m[k + "_p50"], m[k + "_p90"], m[k + "_mean"] = np.percentile(v, 50), np.percentile(v, 90), np.mean(v)
    # Echo check: how long a finished mic line waited for the other side's transcript.
    if s["opts"].get("speed", "1") == "0":
        free, own = 0.0, {}
        for c in chunks:
            free = max(free, c["cut"]) + (c.get("vad_ms", 0) + c.get("asr_ms", 0)) / 1e3
            own[(c["source"], round(c["start"], 3))] = free
    else:
        own = {(c["source"], round(c["start"], 3)): c["got"] + (c.get("vad_ms", 0) + c.get("asr_ms", 0)) / 1e3 for c in chunks}
    hold = [t - own[(l["source"], round(l["start"], 3))] for l, t in zip(lines, shown) if l["source"] == "me"] or [0]
    m["held"], m["hold_mean"], m["hold_max"] = np.mean([h > 0.05 for h in hold]), np.mean(hold), np.max(hold)
    asr = [c for c in chunks if "asr_ms" in c]
    m["asr_calls"], m["asr_s"] = len(asr), sum(c["len"] for c in asr)
    m["asr_busy"], m["asr_med"] = sum(c["asr_ms"] for c in asr) / 1e3, np.median([c["asr_ms"] for c in asr])
    m["chunk_len"] = np.mean([c["len"] for c in asr])
    m["forced"] = np.mean([c["cut"] - c["start"] >= float(s["opts"].get("max", 15)) - 0.01 for c in asr])
    m["vad_ms"] = sum(c.get("vad_ms", 0) for c in chunks)
    return m

if __name__ == "__main__":
    ref = json.load(open(sys.argv[1]))
    print("run | min/max/pause | calls | len | forced% | CER% me/oth/all (raw) | speech p50/p90 | end p50/p90 me | end p50/p90 oth | ASR busy s (audio s) | med ms | lost% | mic held% mean/max s")
    for p in sys.argv[2:]:
        m = measure(ref, p); o = m["opts"]
        print(f'{p.split("/")[-1][:-6]} | {o.get("min",4)}/{o.get("max",15)}/{o.get("pause",0.5)} | {m["asr_calls"]} | {m["chunk_len"]:.1f} | {100*m["forced"]:.0f} | '
              f'{100*m["cer_me"]:.1f}/{100*m["cer_others"]:.1f}/{100*m["cer"]:.1f} ({100*m["cer_raw"]:.1f}) | {m["speech_p50"]:.1f}/{m["speech_p90"]:.1f} | '
              f'{m["end_me_p50"]:.1f}/{m["end_me_p90"]:.1f} | {m["end_others_p50"]:.1f}/{m["end_others_p90"]:.1f} | {m["asr_busy"]:.2f} ({m["asr_s"]:.0f}) | {m["asr_med"]:.0f} | {100*m["lost"]:.1f} | {100*m["held"]:.0f} {m["hold_mean"]:.1f}/{m["hold_max"]:.1f}')
