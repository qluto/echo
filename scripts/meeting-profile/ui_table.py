"""usage: uv run --no-project --with numpy python ui_table.py <out prefix from ui.sh>..."""
import csv, sys
import numpy as np
print("run | host CPU% mW | WebContent CPU% mW | GPU process CPU% mW | total CPU% mW | GPU ms/s | WebContent MB | event→paint ms p50/max")
for p in sys.argv[1:]:
    r = [x for x in csv.DictReader(open(p + ".csv")) if x["p2_gpu_pct"]]
    m = lambda k: np.median([float(x[k]) for x in r])
    paint = [float(l.split()[1]) for l in open(p + ".log") if l.startswith("painted_ms")]
    c = [(m(f"p{i}_cpu_pct"), m(f"p{i}_cpu_mw")) for i in range(3)]
    print(p.split("/")[-1], "|", " | ".join(f"{a:.1f} {b:.0f}" for a, b in c), f"| {sum(a for a,_ in c):.1f} {sum(b for _,b in c):.0f} | {10*sum(m(f'p{i}_gpu_pct') for i in range(3)):.1f} | {m('p1_footprint_mb'):.0f} | " + (f"{np.median(paint):.0f}/{max(paint):.0f} (n={len(paint)})" if paint else "-"))
