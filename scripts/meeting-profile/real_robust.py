"""Real recordings with noise or echo added, against the transcript of the clean audio. Aggregates only.
usage: real_robust.sh pipes `meeting-profile many` in here, so transcripts are never written or shown."""
import json, sys
from collections import defaultdict
import numpy as np
from rapidfuzz.distance import Levenshtein
from analyze import kana, shown_times
rows = defaultdict(list); ref = {}
def runs():
    recs = []
    for l in sys.stdin:
        recs.append(json.loads(l))
        if recs[-1].get("summary"):
            yield [r for r in recs if "chunk" in r], [r for r in recs if "line" in r], recs[-1]
            recs = []
for chunks, lines, s in runs():
    rec, eng, case, conf = (s["opts"][k] for k in ("rec", "engine", "case", "conf"))
    mine = [(l, w) for l, w in zip(lines, shown_times(chunks, lines, s)) if l["source"] == "me"]
    text = kana("".join(l["line"] for l, _ in sorted(mine, key=lambda x: x[0]["start"])))
    if conf == "ref": ref[rec, eng, case] = text; continue
    if len(ref[rec, eng, case]) < 50: continue
    asr = [c for c in chunks if "asr_ms" in c and c["source"] == "me"]
    wait = np.concatenate([w - np.arange(l["start"], l["end"], .1) for l, w in mine])
    base = ref[rec, eng, case]
    ops = Levenshtein.editops(base, text)
    n = lambda t: 100 * sum(o.tag == t for o in ops) / len(base)
    rows[eng, case, conf].append((rec, 100 * len(ops) / len(base), n("delete"), n("insert"), 100 * np.mean([c["cut"] - c["start"] >= 14.99 for c in asr]), np.percentile(wait, 50)))
print("engine case config | diff% per recording | mean diff% (missing, extra) | forced% | wait p50 s")
for (e, c, f), v in rows.items():
    m = np.mean([x[1:] for x in v], 0)
    print(f'{e:9s}{c:7s}{f:7s}| ' + " ".join(f"{x[1]:5.1f}" for x in v) + f" | {m[0]:5.1f} ({m[1]:4.1f}, {m[2]:4.1f}) | {m[3]:3.0f} | {m[4]:.1f}")
