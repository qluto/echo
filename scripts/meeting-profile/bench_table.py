"""usage: uv run --no-project --with numpy python bench_table.py <prefix>...   (see bench.sh)"""
import csv, json, sys
import numpy as np
print("engine | gap | len s | median ms | mel/enc/dec ms | syncs | busy ms/s | CPU ms/s | GPU mJ/s | DRAM mJ/s | CPU mJ/s | total mJ per audio s | GPU W busy")
for p in sys.argv[1:]:
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(p + ".csv")) if r["p0_gpu_pct"]]
    idle = [r for r in rows if r["p0_gpu_pct"] == 0 and r["p0_cpu_pct"] < 1]
    base = {k: np.median([r[k] for r in idle]) if idle else 0 for k in ("sys_gpu_mw", "sys_dram_mw")}
    for m in map(json.loads, open(p + ".jsonl")):
        mj = {}
        for k in base:
            # Overlap of each sampler row with the run.
            mj[k] = sum((r[k] - base[k]) * max(0, min(r["t"], m["t1"]) - max(r["t"] - r["dt"], m["t0"])) for r in rows if r["p0_gpu_pct"] > 0) / m["audio_s"]
        g, d, c = mj["sys_gpu_mw"], mj["sys_dram_mw"], m["cpu_mj_per_audio_s"]
        print(f'{m["engine"]} | {m["gap"]:g} | {m["len"]:g} | {m["median_ms"]:.0f} | {m["mel_ms"]:.0f}/{m["enc_ms"]:.0f}/{m["dec_ms"]:.0f} | {m["syncs"]:.0f} | {m["busy_ms_per_audio_s"]:.1f} | {m["cpu_ms_per_audio_s"]:.2f} | {g:.0f} | {d:.0f} | {c:.0f} | {g+d+c:.0f} | {g/m["busy_ms_per_audio_s"]:.1f}')
