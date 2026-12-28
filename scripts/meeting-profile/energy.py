"""Energy of replay runs from the sampler's CSV (100 ms rows).

usage: uv run --no-project --with numpy python energy.py <prefix>...

GPU and DRAM rails are system-wide, so only rows in which the harness used the
GPU count, minus the rail's median over its idle rows. CPU energy is the
process's own (proc_pid_rusage). Everything is per second of *meeting*.
`run` is the whole-run alternative for the GPU rail (all rows, minus its 5th
percentile): it includes other apps' GPU use, but is the only valid one for
whisper.cpp, whose GPU time is credited in lumps after long command buffers, so
that "idle" rows carry its energy (its GPU/DRAM/total columns are meaningless).
Rows in which other processes used the GPU at the same time can't be told
apart; `other` is the GPU rail's mean over the harness's idle rows.
"""
import csv, json, sys
import numpy as np

def energy(prefix):
    s = next(json.loads(l) for l in open(prefix + ".jsonl") if '"summary":true' in l)
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(prefix + ".csv")) if r["p0_gpu_pct"]]
    rows = [r for r in rows if s["t0"] <= r["t"] <= s["t1"] + 0.1]
    g = lambda k: np.array([r[k] for r in rows])
    dt, busy = g("dt"), g("p0_gpu_pct") > 0
    out = {"gpu_ms": (g("p0_gpu_pct") / 100 * dt).sum() * 1e3}
    for rail in ("gpu", "dram"):
        mw = g(f"sys_{rail}_mw")
        out[rail + "_mj"] = ((mw - np.median(mw[~busy])) * dt)[busy].sum()
    mw = g("sys_gpu_mw")
    out["run_gpu"] = ((mw - np.percentile(mw, 5)) * dt).sum()
    out["cpu_mj"], out["cpu_ms"] = s["cpu_j"] * 1e3, s["cpu_s"] * 1e3
    out = {k: v / s["audio_s"] for k, v in out.items()}
    out["total_mw"] = out["gpu_mj"] + out["dram_mj"] + out["cpu_mj"]  # mJ per s of meeting = mW
    out["other_gpu_mw"] = g("sys_gpu_mw")[~busy].mean()
    out["footprint_mb"] = max(r["p0_footprint_mb"] for r in rows)
    out["opts"] = s["opts"]
    return out

if __name__ == "__main__":
    print("run | GPU ms/s | GPU mW (run) | DRAM mW | CPU ms/s | CPU mW | total mW | footprint MB | (other GPU mW)")
    for p in sys.argv[1:]:
        e = energy(p)
        print(f'{p.split("/")[-1]} | {e["gpu_ms"]:.1f} | {e["gpu_mj"]:.0f} ({e["run_gpu"]:.0f}) | {e["dram_mj"]:.0f} | {e["cpu_ms"]:.1f} | {e["cpu_mj"]:.0f} | {e["total_mw"]:.0f} | {e["footprint_mb"]:.0f} | {e["other_gpu_mw"]:.0f}')
