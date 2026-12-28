"""Segmentation on a real recording, aggregates only: never prints transcript text.

usage: uv run --no-project --with rapidfuzz --with pykakasi --with numpy python real.py <reference run.jsonl> <run.jsonl>...

There is no reference transcript, so `diff` is the reading (kana) distance to the
first run (longest chunks): it says how much segmentation changes the text, not
which text is right. Runs are `replay … solo=1 mic=<file> speed=0`.
"""
import sys
import numpy as np
from rapidfuzz.distance import Levenshtein
from analyze import kana, load, shown_times

base = None
print("run | min/max/pause | ASR calls | skipped | mean len s | forced% | wait p50/p90 s | kana chars | diff% | ASR busy ms per audio s")
for p in sys.argv[1:]:
    chunks, lines, s = load(p)
    text = kana("".join(l["line"] for l in sorted(lines, key=lambda l: l["start"])))
    base = base or text
    asr = [c for c in chunks if "asr_ms" in c]
    mic = [c for c in chunks if c["source"] == "me"]
    shown = shown_times(chunks, lines, s)
    wait = np.concatenate([w - np.arange(l["start"], l["end"], 0.1) for l, w in zip(lines, shown)])
    o = s["opts"]; mx = float(o.get("max", 15))
    print(f'{p.split("/")[-1][:-6]} | {o.get("min",4)}/{o.get("max",15)}/{o.get("pause",0.5)} | {len(asr)} | {len(mic)-len(asr)} | {np.mean([c["len"] for c in asr]):.1f} | '
          f'{100*np.mean([c["cut"]-c["start"] >= mx-0.01 for c in asr]):.0f} | {np.percentile(wait,50):.1f}/{np.percentile(wait,90):.1f} | {len(text)} | '
          f'{100*Levenshtein.distance(base,text)/max(1,len(base)):.1f} | {sum(c["asr_ms"] for c in asr)/s["audio_s"]:.1f}')
