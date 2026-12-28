"""Mean speech→screen latency split into: waiting for the cut, VAD+ASR (with queueing), echo hold.
usage: latency_parts.py <ref.json> <speed=0 run.jsonl>...   (averaged over the runs, per source)"""
import json, sys
import numpy as np
from analyze import load, shown_times
ref = json.load(open(sys.argv[1])); acc = {"me": [], "others": []}
for p in sys.argv[2:]:
    chunks, lines, s = load(p); shown = shown_times(chunks, lines, s)
    free, own = 0.0, {}
    for c in chunks:
        free = max(free, c["cut"]) + (c.get("vad_ms", 0) + c.get("asr_ms", 0)) / 1e3
        own[(c["source"], round(c["start"], 3))] = (c["cut"], free)
    for u in ref:
        for l, w in zip(lines, shown):
            if l["source"] != u["source"]: continue
            cut, done = own[(l["source"], round(l["start"], 3))]
            for t in np.arange(max(u["start"], l["start"]), min(u["end"], l["end"]), 0.1):
                acc[u["source"]].append((cut - t, done - cut, w - done))
print("source | wait for cut s | VAD+ASR s | echo hold s | total s")
for k, v in acc.items():
    a = np.mean(v, axis=0); print(f"{k} | {a[0]:.2f} | {a[1]:.2f} | {a[2]:.2f} | {a.sum():.2f}")
