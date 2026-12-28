"""Chunk / VAD / echo-check breakdown of product-setting runs. usage: breakdown.py <ref.json> <run.jsonl>..."""
import json, sys
import numpy as np
ref = json.load(open(sys.argv[1]))
for p in sys.argv[2:]:
    R = [json.loads(l) for l in open(p)]
    C = [r for r in R if "chunk" in r]; A = [c for c in C if "asr_ms" in c]; sm = R[-1]
    v = [c["vad_ms"] for c in C if "vad_ms" in c]
    print(f'{p.split("/")[-1]}: chunks {len(C)}, silent {sum(c["silent"] for c in C)}, skipped by VAD+noise floor {sum("vad_ms" in c and "asr_ms" not in c for c in C)}, '
          f'VAD ms mean {np.mean(v):.1f} max {max(v):.0f} total {sum(v):.0f}, ASR thread CPU {sum(c["asr_cpu_ms"] for c in A):.0f} ms, audio thread CPU {1e3*sm["audio_thread_cpu_s"]:.0f} ms, '
          f'mic ASR chunks flagged others_active {100*np.mean([c["others_active"] for c in A if c["source"]=="me"]):.0f}%')
    lines = {(l["source"], round(l["start"], 2)) for l in R if "line" in l}
    for c in A:
        if c["source"] == "me" and c.get("chars", 0) and ("me", round(c["start"], 2)) not in lines:
            said = [r["text"][:24] for r in ref if r["source"] == "me" and r["start"] < c["start"] + c["len"] and r["end"] > c["start"]]
            print(f'   dropped mic chunk {c["start"]:.0f}-{c["start"]+c["len"]:.0f}s ({c["chars"]} chars, VAD {"speech" if c["heard"] else "none"}); user said {said}')
