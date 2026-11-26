import sys
import io
import json
import contextlib

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL
import ask7


def get_picks(path):
    old = sys.argv
    sys.argv = [old[0], path]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ask7.main()
    finally:
        sys.argv = old
    res = None
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    return res or {"labelled": [], "picks": []}


def rank_values(vals):
    # lower is better; equal (within tolerance) values share a rank
    out = {}
    names = sorted(vals, key=lambda k: vals[k])
    rank = 0
    prev = None
    for k in names:
        v = vals[k]
        if prev is not None and not np.isclose(v, prev, rtol=1e-9, atol=1e-12):
            rank += 1
        out[k] = rank
        prev = v
    return out


def analyse(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    y = [to_float(r[gi]) if len(r) > gi else None for r in rows]
    known = [i for i, v in enumerate(y) if v is not None]
    res = get_picks(path)
    picks = res["picks"]
    if not known:
        return None
    rng = np.random.RandomState(0)
    rand = list(rng.choice(known, size=min(12, len(known)), replace=False))
    pk = [i for i in picks if y[i] is not None]
    pval = min(y[i] for i in pk) if pk else float("inf")
    rval = min(y[i] for i in rand)
    bidx = min(known, key=lambda i: (y[i], i))
    bval = y[bidx]
    ranks = rank_values({"picker": pval, "random": rval, "best": bval})
    return picks, rand, pval, rval, bval, bidx, ranks


def main():
    path = sys.argv[1]
    out = analyse(path)
    if out is None:
        print("No known bills.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    picks, rand, pval, rval, bval, bidx, ranks = out
    print(f"Picker's 12 rows: {picks}")
    print(f"  cheapest bill among them: {pval:.4f}")
    print(f"Random 12 rows: {[int(i) for i in rand]}")
    print(f"  cheapest bill among them: {rval:.4f}")
    print(f"Cheapest config ever seen: row {bidx}, bill {bval:.4f}")
    print(f"Ranks (0 best): {ranks}")
    pick = int(picks[0]) if picks else None
    print("RESULT " + json.dumps({"ranks": {k: int(v) for k, v in ranks.items()}, "pick": pick}))


if __name__ == "__main__":
    main()
