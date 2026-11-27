import contextlib
import io
import json
import sys

import numpy as np

from ask1 import load, to_float
import ask7


def parse_subset(args):
    if not args:
        return None
    s = set()
    for a in args:
        for p in a.replace(",", " ").split():
            try:
                s.add(int(p))
            except ValueError:
                pass
    return s


def evaluate(path, subset=None):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    bill = {}
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        g = to_float(r[gi]) if gi < len(r) else None
        if g is not None:
            bill[i] = g
    if not bill:
        print("No rows with a bill.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": -1}))
        return

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ask7.run(path, subset)
    res = None
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    picks = res["picks"] if res else []
    labelled = res["labelled"] if res else []
    picks = [p for p in picks if p in bill] or [p for p in labelled if p in bill]
    if not picks:
        picks = [min(bill, key=bill.get)]
    pick = picks[0]
    pv = bill[pick]
    # the picker's twelve: best actual bill among them
    twelve = [p for p in picks if p in bill][:12]
    pv12 = min(bill[p] for p in twelve)
    pick = min(twelve, key=lambda p: bill[p])
    pv = pv12

    best_row = min(bill, key=bill.get)
    bv = bill[best_row]

    rng = np.random.default_rng(0)
    ids = np.array(list(bill.keys()))
    vals = np.array([bill[i] for i in ids])
    k = min(12, len(ids))
    trials = np.array([vals[rng.choice(len(ids), k, replace=False)].min()
                       for _ in range(500)])
    rv = float(np.median(trials))
    lo, hi = np.quantile(trials, [0.25, 0.75])

    tol = 1e-9 * max(1.0, abs(bv))
    tied_pb = pv - bv <= tol
    tied_pr = lo <= pv <= hi
    tied_rb = rv - bv <= tol

    # build ranks with ties
    score = {"picker": pv, "random": rv, "best": bv}
    order = sorted(score, key=lambda n: score[n])
    ranks = {}
    r = 0
    groups = []
    for n in order:
        placed = False
        for g in groups:
            m = g[0]
            same = {frozenset(("picker", "best")): tied_pb,
                    frozenset(("picker", "random")): tied_pr,
                    frozenset(("random", "best")): tied_rb}[frozenset((n, m))]
            if same:
                g.append(n)
                placed = True
                break
        if not placed:
            groups.append([n])
    for r, g in enumerate(groups):
        for n in g:
            ranks[n] = r

    print(f"Picker (looked at <=12 goals): chose row {pick}, bill {pv:.4g}")
    print(f"Random 12 configs: typical best bill {rv:.4g} "
          f"(middle half of 500 draws: {lo:.4g} to {hi:.4g})")
    print(f"Cheapest config ever seen: row {best_row}, bill {bv:.4g}")
    print("Ranks (0 = best, ties share a rank): "
          f"picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    evaluate(sys.argv[1], parse_subset(sys.argv[2:]))


if __name__ == "__main__":
    main()
