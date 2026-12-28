"""Compare the violations of two runs of epa.pipeline on the same video (same tracker, so the
same track ids): which alerts a rule change removed, which it added.

    python scripts/compare_runs.py results/base results/top_cut
"""
import argparse
import json
from pathlib import Path


def load(run):
    f = Path(run) / "violations.jsonl"
    return [json.loads(line) for line in open(f) if line.strip()] if f.exists() else []


def key(v):
    return v["track_id"], v["rule"]


def describe(v):
    what = v.get("missing") or v["rule"]
    if v.get("headwear") == "other_headwear":
        what = "not a hard hat"
    return (f'  t={v["t"]:7.2f}s  track #{v["track_id"]:<5} {what:<15} '
            f'box top y={v["box"][1]:.0f}  ({v.get("evidence_type", "")})')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("new")
    a = p.parse_args()
    A, B = load(a.base), load(a.new)

    def match(v, others):
        return any(key(o) == key(v) and abs(o["t"] - v["t"]) < 1.5 for o in others)

    removed = [v for v in A if not match(v, B)]
    added = [v for v in B if not match(v, A)]
    print(f"{a.base}: {len(A)} alerts   {a.new}: {len(B)} alerts")
    print(f"removed by the change: {len(removed)}")
    for v in removed:
        print(describe(v))
    print(f"added by the change: {len(added)}")
    for v in added:
        print(describe(v))


if __name__ == "__main__":
    main()
