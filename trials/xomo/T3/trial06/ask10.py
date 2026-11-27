import csv
import json
import random
import sys

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def build(header, rows):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-")]
    in_idx = [i for i, h in enumerate(header)
              if not h.endswith("X") and not h.endswith("-") and not h.endswith("+")
              and h[:1].isupper()]
    n = len(rows)
    G = np.full((n, len(goal_idx)), np.nan)
    for r, row in enumerate(rows):
        for j, i in enumerate(goal_idx):
            if i < len(row):
                v = to_float(row[i].strip())
                if v is not None:
                    G[r, j] = v
    X = np.full((n, len(in_idx)), np.nan)
    for r, row in enumerate(rows):
        for j, i in enumerate(in_idx):
            if i < len(row):
                v = to_float(row[i].strip())
                if v is not None:
                    X[r, j] = v
    means = np.nanmean(np.where(np.isnan(X), np.nan, X), axis=0)
    means = np.where(np.isnan(means), 0, means)
    X = np.where(np.isnan(X), means, X)
    return X, G


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    span = np.where(hi - lo == 0, 1, hi - lo)
    N = (G - lo) / span
    s = np.sqrt(np.nanmean(N ** 2, axis=1))
    s = np.where(np.isnan(G).any(axis=1), np.inf, s)
    return s


def farthest_first(X, valid, k, rng):
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = np.where(hi - lo == 0, 1, hi - lo)
    Z = (X - lo) / span
    cand = [i for i in range(len(X)) if valid[i]]
    if len(cand) <= k:
        return cand
    chosen = [rng.choice(cand)]
    d = np.linalg.norm(Z - Z[chosen[0]], axis=1)
    while len(chosen) < k:
        dd = np.where(valid, d, -1)
        nxt = int(np.argmax(dd))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(Z - Z[nxt], axis=1))
    return chosen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, G = build(header, rows)
    s = scores(G)
    valid = np.isfinite(s)
    rng = random.Random(1)

    given = []
    for a in sys.argv[2:]:
        try:
            given.append(int(a))
        except ValueError:
            pass
    given = [g for g in given if 0 <= g < len(rows) and valid[g]][:12]

    looked = given if given else farthest_first(X, valid, 12, rng)
    pick = min(looked, key=lambda i: s[i])

    cand = [i for i in range(len(rows)) if valid[i]]
    rnd = rng.sample(cand, min(12, len(cand)))
    rnd_pick = min(rnd, key=lambda i: s[i])
    best = int(np.argmin(s))

    vals = {"picker": s[pick], "random": s[rnd_pick], "best": s[best]}
    tol = 0.01
    ranks = {}
    for k, v in vals.items():
        ranks[k] = sum(1 for o in vals.values() if o < v - tol)
    # compact ranks (dense)
    uniq = sorted(set(ranks.values()))
    ranks = {k: uniq.index(v) for k, v in ranks.items()}

    print("Score = distance to ideal over normalised EFFORT-, MONTHS-, DEFECTS-, RISKS- (0 is best).")
    print(f"Rows: {len(rows)}; picker looked at {len(looked)} rows: {looked}")
    print(f"Picker's row {pick}: score {s[pick]:.4f}, goals {G[pick].tolist()}")
    print(f"Best of 12 random rows {rnd_pick}: score {s[rnd_pick]:.4f}, goals {G[rnd_pick].tolist()}")
    print(f"Best row in whole set {best}: score {s[best]:.4f}, goals {G[best].tolist()}")
    print(f"Ranks (0 best, ties within {tol} share): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
