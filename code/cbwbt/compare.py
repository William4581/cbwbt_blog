"""Runs the code controller and the SuperMimic policy on the same motions with the same random draws, and prints one table.

    python -m cbwbt.compare                                             # the example motion
    python -m cbwbt.compare --clips my_clips.txt --root my_data    # any list of clips
"""

import argparse
import os
from pathlib import Path

import numpy as np

from . import evaluate

HOME = Path(__file__).resolve().parents[1]
DELAY = {"official": "computing time", "official_delay": "computing time + 0-40 ms"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("controllers", nargs="*", type=Path, default=[HOME / "controllers/x2", HOME / "policies/supermimic"])
    p.add_argument("--clips", type=Path, default=HOME / "examples/clips.txt", help="text file, one clip per line relative to --root")
    p.add_argument("--root", type=Path, default=HOME / "examples")
    p.add_argument("--seeds", type=int, default=3, help="random draws per clip")
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 4)), help="episodes at once; too many slow each other down, which counts as delay")
    a = p.parse_args()
    clips = [c for c in a.clips.read_text().split("\n") if c.strip()]
    jobs = [(str(a.root / c), s, cond, 50, True, 0, False, 1., False, False, False) for cond in DELAY for c in clips for s in range(a.seeds)]
    print(f"{len(clips)} clips, {a.seeds} draws each\n\n{'controller':<12} {'command delay':<25} {'finished':>9} {'joint error':>12} {'position error':>15} "
          f"{'step: typical':>14} {'slowest':>9}")
    for folder in a.controllers:
        rows = list(evaluate.run(folder, jobs, a.workers))
        for cond, delay in DELAY.items():
            r = [x for x in rows if x["condition"] == cond]
            crash = [x["fail"] for x in r if str(x["fail"]).startswith("crash")]
            if crash:
                raise SystemExit(crash[0])
            mean = lambda k: np.mean([x["errors"][k] for x in r])
            print(f"{folder.name:<12} {delay:<25} {sum(x['done'] for x in r):>5.0f}/{len(r):<3} {mean('joint_position_rad'):>8.3f} rad "
                  f"{100 * mean('body_position_m'):>12.1f} cm {np.median([x['ms']['p50'] for x in r]):>11.1f} ms {max(x['ms']['max'] for x in r):>6.1f} ms", flush=True)


if __name__ == "__main__":
    main()
