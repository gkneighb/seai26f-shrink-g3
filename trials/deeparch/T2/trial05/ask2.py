import sys
import json
from ask1 import load, to_num

GOAL = "Aws-theano-"


def build_features(header, rows, goal_idx):
    cols = [j for j in range(len(header)) if j != goal_idx]
    info = {}
    for j in cols:
        vals = [r[j].strip() if j < len(r) else "?" for r in rows]
        nums = [to_num(v) for v in vals]
        present = [v for v in vals if v not in ("?", "")]
        numeric = bool(present) and all(to_num(v) is not None for v in present)
        if numeric:
            xs = [x for x in nums if x is not None]
            lo, hi = min(xs), max(xs)
            info[j] = ("num", lo, (hi - lo) or 1.0)
        else:
            info[j] = ("cat", None, None)
    return cols, info


def feat(r, j, info):
    if j >= len(r):
        return None
    s = r[j].strip()
    if s in ("?", ""):
        return None
    kind, lo, rng = info[j]
    if kind == "num":
        x = to_num(s)
        return None if x is None else (x - lo) / rng
    return s


def dist(a, b, cols, info):
    d = 0.0
    for j in cols:
        x, y = a[j], b[j]
        if x is None or y is None:
            d += 0.25
        elif info[j][0] == "num":
            d += (x - y) ** 2
        else:
            d += 0.0 if x == y else 1.0
    return d ** 0.5


def predict(path, k=5):
    header, rows = load(path)
    goal_idx = header.index(GOAL)
    cols, info = build_features(header, rows, goal_idx)
    known, unknown = [], []
    for i, r in enumerate(rows):
        v = to_num(r[goal_idx]) if goal_idx < len(r) else None
        f = {j: feat(r, j, info) for j in cols}
        if v is None:
            unknown.append((i, f))
        else:
            known.append((f, v))
    guesses = {}
    if known:
        allv = sorted(v for _, v in known)
        median = allv[len(allv) // 2]
    else:
        median = 0.0
    for i, f in unknown:
        if not known:
            guesses[str(i)] = {GOAL: median}
            continue
        ds = sorted(((dist(f, kf, cols, info), v) for kf, v in known),
                    key=lambda t: t[0])[:k]
        w = [1.0 / (d + 1e-3) for d, _ in ds]
        g = sum(wi * v for wi, (_, v) in zip(w, ds)) / sum(w)
        guesses[str(i)] = {GOAL: g}
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    guesses = predict(sys.argv[1])
    print("Guessed bills for configs not yet run (nearest-neighbour estimate):")
    for r, g in guesses.items():
        print(" row %s: %.4f" % (r, g[GOAL]))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
