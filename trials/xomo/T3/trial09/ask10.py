import sys
import csv
import json
import random

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = []
    for i, h in enumerate(header):
        if h[-1] in "+-" or h.endswith("X") or not h[0].isupper():
            continue
        feats.append(i)
    n = len(rows)
    G = np.full((n, len(goals)), np.nan)
    for r, row in enumerate(rows):
        for j, gi in enumerate(goals):
            v = to_float(row[gi]) if gi < len(row) else None
            if v is not None:
                G[r, j] = v
    F = np.full((n, len(feats)), np.nan)
    for r, row in enumerate(rows):
        for j, fi in enumerate(feats):
            v = to_float(row[fi]) if fi < len(row) else None
            if v is not None:
                F[r, j] = v
    keep = [j for j in range(F.shape[1]) if not np.all(np.isnan(F[:, j]))]
    F = F[:, keep]
    means = np.nanmean(F, axis=0) if F.shape[1] else None
    if F.shape[1]:
        idx = np.where(np.isnan(F))
        F[idx] = np.take(means, idx[1])
    signs = np.array([1.0 if header[g].endswith("+") else -1.0 for g in goals])
    return G, F, signs


def scores(G, signs):
    # lower is better; normalised distance to the ideal point
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    N = (G - lo) / rng
    N = np.where(signs > 0, 1 - N, N)
    s = np.sqrt(np.nansum(N ** 2, axis=1) / G.shape[1])
    s[np.any(np.isnan(G), axis=1)] = np.inf
    return s


def picker(F, S, valid, forced, rng):
    if forced:
        looked = forced[:12]
    else:
        k = 6
        first = rng.sample(valid, min(k, len(valid)))
        looked = list(first)
        try:
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=100, random_state=1)
            model.fit(F[first], S[first])
            pred = model.predict(F)
            order = sorted((r for r in valid if r not in first), key=lambda r: pred[r])
            looked += order[: 12 - len(looked)]
        except Exception:
            looked += rng.sample([r for r in valid if r not in first],
                                 min(12 - len(first), len(valid) - len(first)))
    best = min(looked, key=lambda r: S[r])
    return best, looked


def main():
    path = sys.argv[1]
    forced = [int(a) for a in sys.argv[2:]]
    header, rows = load(path)
    G, F, signs = build(header, rows)
    S = scores(G, signs)
    valid = [r for r in range(len(rows)) if np.isfinite(S[r])]
    rng = random.Random(2024)
    pick, looked = picker(F, S, valid, forced, rng)
    rnd = rng.sample(valid, min(12, len(valid)))
    rbest = min(rnd, key=lambda r: S[r])
    best = min(valid, key=lambda r: S[r])

    vals = {"picker": S[pick], "random": S[rbest], "best": S[best]}
    distinct = sorted({round(float(v), 9) for v in vals.values()})
    ranks = {k: distinct.index(round(float(v), 9)) for k, v in vals.items()}

    print("Score = normalised distance to the ideal on all goals (0 is ideal, lower is better).")
    print(f"Rows: {len(rows)}, usable: {len(valid)}")
    print(f"Picker looked at rows {looked}; chose row {pick}, score {S[pick]:.4f}")
    print(f"Random 12 rows {sorted(rnd)}; best of them row {rbest}, score {S[rbest]:.4f}")
    print(f"Best row in the whole set: row {best}, score {S[best]:.4f}")
    for name, r in (("picker", pick), ("random", rbest), ("best", best)):
        gv = ", ".join(f"{header[i]}={rows[r][i]}" for i in range(len(header)) if header[i][-1] in "+-")
        print(f"  {name}: {gv}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
