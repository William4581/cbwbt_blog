"""How the episodes of a run end, per skill:  python tools/ends.py RUN.json --lists ...
ok = arrived; stand_off = upright on the reference's level but over 0.5 m away or not yet at its height; low = upright on the right level, pelvis
over 0.15 m lower than the reference; wrong_level = upright on another level (never mounted, or fell off); down = not upright."""
import argparse, json
from collections import Counter
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("run", type=Path); p.add_argument("--lists", nargs="+", type=Path, required=True); p.add_argument("--show", default="")
a = p.parse_args()
skill = {}
for f in a.lists:
    for c in f.read_text().split():
        skill.setdefault(c, f.stem.split("_", 1)[1])
def kind(r):
    e = r["end"]
    if r["arrived"]: return "ok"
    if e["up"] < .7: return "down"
    if abs(e["level"] - e["ref_level"]) > .08: return "wrong_level"
    if e["over"] < e["ref_over"] - .15: return "low"
    return "stand_off"
rows = json.loads(a.run.read_text())["episodes"]
table = {}
for r in rows:
    table.setdefault(skill.get(Path(r["clip"]).name, "?"), Counter())[kind(r)] += 1
kinds = ["ok", "stand_off", "low", "wrong_level", "down"]
print(f"{'skill':14s}" + "".join(f"{k:>12s}" for k in kinds))
for n in sorted(table): print(f"{n:14s}" + "".join(f"{table[n][k]:12d}" for k in kinds))
print(f"{'ALL':14s}" + "".join(f"{sum(t[k] for t in table.values()):12d}" for k in kinds))
for r in sorted(rows, key=lambda r: r["clip"]):
    if a.show and kind(r) in a.show.split(","):
        e = r["end"]; print(f"  {kind(r):11s} {skill.get(Path(r['clip']).name,'?')[:9]:9s} {Path(r['clip']).name[:52]:52s} left@{r['left_at']:4d}/{r['planned']} phase {r.get('phase',0):.0f} over {e['over']:.2f}/{e['ref_over']:.2f} up {e['up']:.2f} level {e['level']:.2f}/{e['ref_level']:.2f} xy {e['xy']:.2f}")
