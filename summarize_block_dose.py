"""Aggregate the block-dose benchmark and check paired evaluation invariants."""
import argparse
from collections import Counter
import gzip
import json


def summarize(runs):
    targets = [t for r in runs for t in r["targets"]]
    seeds = [t["seed"] for t in targets]
    assert len(set(seeds)) == len(seeds), "duplicate model seed"
    rows = {}
    for target in targets:
        splits = [set(target[k]) for k in ("fit", "validation", "held")]
        assert sum(map(len, splits)) == len(set.union(*splits))
        for site in target["sites"].values():
            baseline = site["controls"]["no_edit"]

            def add(name, record):
                assert baseline["count"] == record["count"]
                rows.setdefault(name, []).append((target["seed"], record, baseline["total"]))

            for name, record in site["controls"].items():
                add(name, record)
            for method, record in site["methods"].items():
                grid = {tuple(r["dose"]): r for r in record["grid"]}
                assert len(grid) == 36 and grid[(0., 0.)]["total"] == baseline["total"]
                for label, keep in (
                    ("shared", lambda k, v: k == v),
                    ("separate", lambda k, v: True),
                    ("key_only", lambda k, v: v == 0),
                    ("value_only", lambda k, v: k == 0),
                ):
                    row = record[label]
                    best = min((d for d in grid if keep(*d)),
                               key=lambda d: (grid[d]["validation_error_total"], sum(d), max(d), d))
                    assert best == tuple(row["dose"]) and row["total"] == grid[best]["total"]
                    add(f"{method}:{label}", row)
                assert record["held_site_oracle"]["total"] == min(r["total"] for r in grid.values())
                assert record["held_query_oracle"]["total"] <= record["held_site_oracle"]["total"]
                for label in ("held_site_oracle", "held_query_oracle"):
                    add(f"{method}:{label}", record[label])

    def reduce(sites):
        n = sum(r["count"] for _, r, _ in sites)
        total = sum(r["total"] for _, r, _ in sites)
        by_seed = Counter()
        for seed, r, base in sites:
            by_seed[seed] += r["total"] - base
        return {"probes": n, "mean_circular_error": total/n,
                "exact": sum(r["exact"] for _, r, _ in sites),
                "improved": sum(r["improved"] for _, r, _ in sites),
                "harmed": sum(r["harmed"] for _, r, _ in sites),
                "models_lower_error": sum(d < 0 for d in by_seed.values()),
                "models_higher_error": sum(d > 0 for d in by_seed.values()),
                "nonzero_sites": sum(any(r["dose"]) for _, r, _ in sites if "dose" in r),
                "model_error_deltas": dict(by_seed)}
    return {"models": len(targets), "perfect_models": sum(t["grid_accuracy"] == 1 for t in targets),
            "metrics": {name: reduce(sites) for name, sites in rows.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    args = p.parse_args()
    with gzip.open(args.input, "rt") as stream:
        print(json.dumps(summarize(json.load(stream)["runs"]), indent=2, allow_nan=False))
