"""Convert SuperMimic bundles with box terrain (<stem>_motion.npz, <stem>_terrain.npz) into clips for cbwbt.

    python tools/convert_bundle.py OUT_DIR BUNDLE_DIR STEM [STEM ...]      or  --list FILE

The output has the fields of examples/squat_and_reach.npz plus `boxes` [K, 7]: x, y, z of the centre, three half sizes, yaw.
Boxes that lie under the floor or are thinner than 1 mm are dropped."""
import argparse
from pathlib import Path

import numpy as np


def yaw_of(q):
    w, x, y, z = q
    assert abs(x) < 1e-3 and abs(y) < 1e-3, "terrain boxes may only turn about the vertical"
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def convert(bundle, stem, out):
    with np.load(bundle / f"{stem}_motion.npz", allow_pickle=True) as m:
        fields = {k: m[k] for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
        names = dict(fps=np.float32(m["fps"]), joint_names=m["reference_joint_names"], body_names=m["body_names"])
    boxes = np.zeros((0, 7))
    terrain = bundle / f"{stem}_terrain.npz"
    if terrain.exists():
        with np.load(terrain, allow_pickle=True) as t:
            rows = t["boxes"].reshape(-1, 10) if "boxes" in t else np.zeros((0, 10))
        rows = [r for r in rows if r[2] + r[9] / 2 > .001 and r[7:].min() > .001]
        boxes = np.array([[*r[:3], *(r[7:] / 2), yaw_of(r[3:7])] for r in rows]).reshape(-1, 7)
    np.savez_compressed(out / f"{stem}.npz", boxes=boxes.astype(np.float32), **fields, **names)
    return boxes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("stems", nargs="*")
    p.add_argument("--list", type=Path)
    a = p.parse_args()
    stems = a.stems + ([s.strip() for s in a.list.read_text().split("\n") if s.strip()] if a.list else [])
    a.out.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        try:
            convert(a.bundle, stem, a.out)
        except Exception as error:
            print("skip", stem, error)
