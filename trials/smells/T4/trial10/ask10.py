import sys
import json

import numpy as np

from ask1 import load, num
from ask7 import pick


def scores(header, rows):
    gi = [header.index(g) for g in ("Is_LM+", "Is_FE+") if g in header]
    s = np.zeros(len(rows))
    for i, r in enumerate(rows):
        for j in gi:
            v = num(r[j]) if j < len(r) else float("nan")
            if v == v:
                s[i] += v
    return s


def compare(path, k=12, seed=0):
    header, rows = load(path)
    s = scores(header, rows)
    n = len(rows)
    _, picks, _, _ = pick(path, k)
    picks = [int(i) for i in picks] or [0]
    best_pick = max(picks, key=lambda i: (s[i], -picks.index(i)))
    rng = np.random.RandomState(seed)
    rand = [int(i) for i in rng.choice(n, size=min(k, n), replace=False)]
    vals = {
        "picker": float(s[best_pick]),
        "random": float(max(s[i] for i in rand)),
        "best": float(s.max()),
    }
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k_: distinct.index(v) for k_, v in vals.items()}
    return picks, best_pick, rand, vals, ranks, int(np.argmax(s))


def main():
    picks, bp, rand, vals, ranks, bi = compare(sys.argv[1])
    print(f"Picker's twelve: {picks}")
    print(f"Random twelve: {rand}")
    print(f"Best smell count in picker's twelve: {vals['picker']:g} (row {bp})")
    print(f"Best smell count in random twelve: {vals['random']:g}")
    print(f"Worst offender in the whole codebase: row {bi}, smell count {vals['best']:g}")
    print("Rank 0 is best; ties share a rank.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(bp)}))


if __name__ == "__main__":
    main()
