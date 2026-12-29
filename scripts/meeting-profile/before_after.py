"""Before/after of before_after.sh runs.
usage: uv run --no-project --with rapidfuzz --with pykakasi --with numpy python before_after.py <ref.json> <run.jsonl>...
`leaked`: mic lines shown although most of their bigrams are the other side's words (what the echo check drops)."""
import json, sys
from analyze import measure, load, raw
ref = json.load(open(sys.argv[1])); others = [r for r in ref if r["source"] == "others"]
bi = lambda t: [t[i:i + 2] for i in range(len(t) - 1)]
def leaked(lines):
    n = 0
    for l in lines:
        b = bi(raw(l["line"]))
        near = set(bi(raw("".join(r["text"] for r in others if r["end"] > l["start"] - 3 and r["start"] < l["end"] + 3))))
        n += l["source"] == "me" and bool(b) and sum(x in near for x in b) / len(b) >= .6
    return n
print("run | forced% | CER% me / others / all | speech->screen p50 / p90 s | me p50 / p90 | me end p50 / p90 | mic lines waiting% mean s | chunks held / mic chunks | leaked")
for p in sys.argv[2:]:
    m = measure(ref, p); chunks, lines, _ = load(p); mic = [c for c in chunks if c["source"] == "me" and "asr_ms" in c]
    print(f'{p.split("/")[-1][:-6]} | {100*m["forced"]:.0f} | {100*m["cer_me"]:.1f} / {100*m["cer_others"]:.1f} / {100*m["cer"]:.1f} | {m["speech_p50"]:.1f} / {m["speech_p90"]:.1f} | {m["speech_me_p50"]:.1f} / {m["speech_me_p90"]:.1f} | '
          f'{m["end_me_p50"]:.1f} / {m["end_me_p90"]:.1f} | {100*m["held"]:.0f} {m["hold_mean"]:.1f} | {sum(c.get("may_echo", c.get("others_active")) for c in mic)} / {len(mic)} | {leaked(lines)}')
