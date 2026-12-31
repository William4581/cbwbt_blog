"""Per-list table of an evaluation:  python tools/report.py RUN.json [RUN2.json ...] --lists LISTS/*.txt [--parts] [--fails]

--parts splits each list into clips played up to standing on the box (`mount`) and clips played whole (see evaluate --mount)."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", type=Path)
p.add_argument("--lists", nargs="+", type=Path, required=True)
p.add_argument("--fails", action="store_true")
p.add_argument("--parts", action="store_true")
a = p.parse_args()
skill = {}
for f in a.lists:
    for c in f.read_text().split():
        skill.setdefault(c, f.stem.split("_", 1)[1])
for run in a.runs:
    rows = json.loads(run.read_text())["episodes"]
    label = lambda r: skill.get(Path(r["clip"]).name, "?") + (":" + r.get("part", "?") if a.parts else "")
    names = sorted({label(r) for r in rows})
    print(f"{'run':28s} {'cond':14s} " + " ".join(f"{n[-18:]:>18s}" for n in names) + "       ALL   (arrived/held of n)")
    for cond in sorted({r["condition"] for r in rows}):
        cells, tot = [], [0, 0, 0]
        for n in names:
            rs = [r for r in rows if r["condition"] == cond and label(r) == n]
            arr, sur = sum(r.get("arrived", 0) for r in rs), sum(r.get("held", 0) for r in rs)
            tot = [tot[0] + arr, tot[1] + sur, tot[2] + len(rs)]
            cells.append(f"{int(arr):2d}/{int(sur):2d}/{len(rs):2d}".rjust(18))
        print(f"{run.stem[:28]:28s} {cond:14s} " + " ".join(cells) + f"   {int(tot[0])}/{int(tot[1])}/{tot[2]}  {tot[0]/max(1,tot[2]):.3f}")
        if a.fails:
            for r in sorted(rows, key=lambda r: r["clip"]):
                if r["condition"] == cond and not r.get("arrived"):
                    print(f"    {skill.get(Path(r['clip']).name,'?')[:10]:10s} {Path(r['clip']).name[:60]:60s} s{r['seed']} {r['steps']}/{r['planned']} {r['fail']} gap {r.get('end_gap',0):.2f}")
