"""Mean over runs of the same engine and min/max/pause. usage: table.py <ref.json> <run.jsonl>..."""
import json, sys, collections
import numpy as np
from analyze import measure
ref = json.load(open(sys.argv[1])); g = collections.OrderedDict()
for p in sys.argv[2:]:
    m = measure(ref, p); o = m["opts"]
    extra = " ".join(f"{k}={o[k]}" for k in ("adapt", "hold", "draft") if k in o)
    g.setdefault((o.get("engine", "haas"), f'{o.get("min",4)}/{o.get("max",15)}/{o.get("pause",0.5)} {extra}'), []).append(m)
print("engine | min/max/pause | n | forced% | CER% | CER range | speech p50 | p90 | end me p50 | p90 | end oth p50 | p90 | ASR s/min | hold mean s | calls")
for (e, c), ms in g.items():
    f = lambda k: np.mean([m[k] for m in ms])
    print(f'{e} | {c} | {len(ms)} | {100*f("forced"):.0f} | {100*f("cer"):.2f} | {100*min(m["cer"] for m in ms):.1f}-{100*max(m["cer"] for m in ms):.1f} | {f("speech_p50"):.1f} | {f("speech_p90"):.1f} | '
          f'{f("end_me_p50"):.1f} | {f("end_me_p90"):.1f} | {f("end_others_p50"):.1f} | {f("end_others_p90"):.1f} | {np.mean([m["asr_busy"]/m["summary"]["audio_s"]*60 for m in ms]):.2f} | {f("hold_mean"):.1f} | {f("asr_calls"):.0f}')
