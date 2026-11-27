import sys
import io
import json
import random
import contextlib

from ask1 import load
from ask2 import num, GOAL
import ask7


def run_picker(path):
    old = sys.argv
    sys.argv = [old[0], path]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ask7.main()
    finally:
        sys.argv = old
    for line in buf.getvalue().splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"labelled": [], "picks": []}


def same(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def dense_ranks(vals):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = 0
    prev = None
    for k in order:
        v = vals[k]
        if prev is not None and not same(v, prev):
            r += 1
        ranks[k] = r
        prev = v
    return ranks


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    y = {}
    for i, r in enumerate(rows):
        v = num(r[gi]) if len(r) > gi else None
        if v is not None:
            y[i] = v
    if not y:
        print("No valid bills.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return

    res = run_picker(path)
    picks = res.get("picks", [])
    pick = picks[0] if picks else min(y, key=lambda i: y[i])
    pk_vals = [y[i] for i in picks if i in y]
    picker_val = min(pk_vals) if pk_vals else float("inf")

    rng = random.Random(0)
    rnd = rng.sample(range(len(rows)), min(12, len(rows)))
    rv = [y[i] for i in rnd if i in y]
    random_val = min(rv) if rv else float("inf")

    best_row = min(y, key=lambda i: y[i])
    best_val = y[best_row]

    vals = {"picker": picker_val, "random": random_val, "best": best_val}
    ranks = dense_ranks(vals)

    print("Picker's twelve (best first): %s" % picks)
    print("Picker's cheapest actual bill among them: %g (chosen row %d)" % (picker_val, pick))
    print("Random twelve: %s, cheapest bill %g" % (rnd, random_val))
    print("Cheapest config ever seen: row %d, bill %g" % (best_row, best_val))
    print("Ranks (0 best): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
