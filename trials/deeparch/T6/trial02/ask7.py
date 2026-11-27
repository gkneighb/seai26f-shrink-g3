import sys, json
from ezr import Tbl, csv, shuffle, srand

BUDGET = 12


def load(path):
    return Tbl(csv(path))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def predict(tbl, i, seen, k=3):
    row = tbl.rows[i]
    ds = sorted((tbl.distx(row, tbl.rows[j]), j) for j, v in seen.items()
                if isnum(v))[:k]
    if not ds:
        return float("inf")
    num = den = 0.0
    for d, j in ds:
        w = 1.0 / (d + 1e-6)
        num += w * seen[j]
        den += w
    return num / den


def choose(tbl, cand, budget=BUDGET, init=5):
    """Active learning: look at goals of at most `budget` rows, using
    nearest-neighbour guesses (on x columns only) to pick which to look at."""
    y = tbl.cols.y[0]
    srand(1234567891)
    order = shuffle(cand)
    seen = {}

    def look(i):
        seen[i] = tbl.rows[i][y.at]

    for i in order[:min(init, budget)]:
        look(i)
    while len(seen) < min(budget, len(cand)):
        rest = [i for i in order if i not in seen]
        if not rest:
            break
        best = min(rest, key=lambda i: (predict(tbl, i, seen), i))
        look(best)
    return seen


def main():
    tbl = load(sys.argv[1])
    n = len(tbl.rows)
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if 0 <= int(a) < n]
    else:
        cand = list(range(n))
    y = tbl.cols.y[0]
    seen = choose(tbl, cand)
    ranked = sorted(seen, key=lambda i: (seen[i] if isnum(seen[i]) else float("inf"), i))
    print("Twelve training runs to launch (found by looking at only %d past bills; %s, lower is better)"
          % (len(seen), y.name))
    for i in ranked:
        r = tbl.rows[i]
        print("row %d: bill=%s  (%s)" % (
            i, seen[i], ", ".join("%s=%s" % (c.name, r[c.at]) for c in tbl.cols.x)))
    print("RESULT " + json.dumps({"labelled": sorted(seen), "picks": ranked}))


if __name__ == "__main__":
    main()
