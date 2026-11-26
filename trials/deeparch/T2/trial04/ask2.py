import sys
import json
import math
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def build_features(header, rows, gi):
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    cols = []
    for i, h in enumerate(header):
        if i == gi or i in ignore:
            continue
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        nums = [to_num(x) for x in raw]
        good = [v for v in nums if v is not None]
        present = [x for x in raw if x not in ("?", "")]
        if good and len(good) >= 0.8 * max(1, len(present)):
            sd = statistics.pstdev(good) if len(good) > 1 else 0.0
            cols.append((i, "num", nums, sd if sd > 0 else 1.0))
        else:
            cols.append((i, "cat", [x if x not in ("?", "") else None for x in raw], 1.0))
    return cols


def dist(cols, a, b):
    s = 0.0
    n = 0
    for _, kind, vals, sd in cols:
        x, y = vals[a], vals[b]
        if x is None or y is None:
            continue
        if kind == "num":
            d = (x - y) / sd
            s += d * d
        else:
            s += 0.0 if x == y else 1.0
        n += 1
    if n == 0:
        return float("inf")
    return math.sqrt(s / n)


def predict(path, subset=None, k=5):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    goals = [to_num(r[gi]) if gi < len(r) else None for r in rows]
    cols = build_features(header, rows, gi)
    known = [n for n, g in enumerate(goals) if g is not None]
    targets = [n for n, g in enumerate(goals) if g is None]
    if subset is not None:
        targets = [n for n in targets if n in subset]
    fallback = statistics.median([goals[n] for n in known]) if known else 0.0
    guesses = {}
    for t in targets:
        ds = sorted((dist(cols, t, n), n) for n in known)
        ds = [(d, n) for d, n in ds if d != float("inf")][:k]
        if not ds:
            guess = fallback
        else:
            ws = [1.0 / (d + 1e-6) for d, _ in ds]
            guess = sum(w * goals[n] for w, (_, n) in zip(ws, ds)) / sum(ws)
        guesses[str(t)] = {GOAL: round(guess, 6)}
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    guesses = predict(sys.argv[1], subset)
    print("Estimated training bill for each config not yet run "
          "(nearest-neighbour average of similar past runs):")
    for n, g in guesses.items():
        print(f"  row {n}: about {g[GOAL]:.4g}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
