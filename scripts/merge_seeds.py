"""Best state over random seeds for the complete-graph collapse sweeps.

E1 holds one sweep per size (seed 7); E1s repeats n = 64, 128, 256 with seeds
101 and 2029. For each exponent this keeps the state with the lowest objective
over the available seeds and rewrites E1/complete-N__iso.tsv and its summary.
The single-seed originals are kept in results/_single_seed/E1/ (outside the E*
folders that collect.py reads). Idempotent: if they exist they are used as the
seed-7 input.

  python scripts/merge_seeds.py --res results
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from costconvexity.sweep import summarize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results")
ap.add_argument("--sizes", default="64,128,256")
ap.add_argument("--seeds", default="101,2029")
args = ap.parse_args()
res = Path(args.res)

for n in map(int, args.sizes.split(",")):
    base = res / "E1" / f"complete-{n}__iso"
    keep = res / "_single_seed" / "E1"
    keep.mkdir(parents=True, exist_ok=True)
    orig = keep / f"complete-{n}__iso.tsv"
    orig_js = keep / f"complete-{n}__iso_summary.json"
    if not orig.exists():
        if not Path(f"{base}.tsv").exists():
            print(f"n={n}: no E1 sweep, skipped")
            continue
        shutil.copy(f"{base}.tsv", orig)
        shutil.copy(f"{base}_summary.json", orig_js)
    dfs = [pd.read_csv(orig, sep="\t").assign(seed=7)]
    for sd in map(int, args.seeds.split(",")):
        f = res / "E1s" / f"complete-{n}__iso__seed{sd}.tsv"
        if f.exists():
            dfs.append(pd.read_csv(f, sep="\t").assign(seed=sd))
    d = pd.concat(dfs)
    best = d.sort_values("F").drop_duplicates("alpha").sort_values("alpha", ascending=False)
    best.drop(columns="seed").to_csv(f"{base}.tsv", sep="\t", index=False)
    js = json.loads(orig_js.read_text())
    js.update(summarize(best))
    js["seed"] = "best of " + ", ".join(str(int(s)) for s in sorted(d.seed.unique()))
    Path(f"{base}_summary.json").write_text(json.dumps(js, indent=1))
    print(f"n={n}: seeds {sorted(int(x) for x in d.seed.unique())}, alpha* = {js['alpha_star']}")
