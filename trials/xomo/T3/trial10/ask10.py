import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyse(header, rows):
    goal_idx = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = {i for i, h in enumerate(header) if h[-1] == "X"}
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and i not in ignore and h != "DATA"]
    n = len(rows)
    G = np.full((n, len(goal_idx)), np.nan)
    for r, row in enumerate(rows):
        for k, i in enumerate(goal_idx):
            try:
                G[r, k] = float(row[i])
            except (ValueError, IndexError):
                pass
    sign = np.array([1.0 if header[i].endswith("-") else -1.0 for i in goal_idx])
    G = G * sign  # now lower is better for all
    cols = []
    for i in feat_idx:
        vals = [row[i] if i < len(row) else "?" for row in rows]
        num = []
        ok = True
        for v in vals:
            if v == "?":
                num.append(np.nan)
            else:
                try:
                    num.append(float(v))
                except ValueError:
                    ok = False
                    break
        if not ok:
            cats = {}
            num = [np.nan if v == "?" else cats.setdefault(v, len(cats)) for v in vals]
        c = np.array(num, dtype=float)
        if np.isnan(c).all():
            c = np.zeros(n)
        c = np.where(np.isnan(c), np.nanmedian(c), c)
        s = c.max() - c.min()
        cols.append((c - c.min()) / s if s > 0 else np.zeros(n))
    X = np.array(cols).T if cols else np.zeros((n, 1))
    return X, G


def score(G, idx, ref):
    lo = np.nanmin(ref, axis=0)
    hi = np.nanmax(ref, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.mean((G[idx] - lo) / span, axis=1)


def choose(G, cand, k=12):
    cand = list(cand)[:k]
    s = score(G, cand, G[cand])
    return cand[int(np.argmin(s))]


def spread(X, valid, k, rng):
    first = rng.choice(valid)
    chosen = [first]
    d = np.linalg.norm(X[valid] - X[first], axis=1)
    pos = {r: i for i, r in enumerate(valid)}
    while len(chosen) < min(k, len(valid)):
        j = int(np.argmax(d))
        chosen.append(valid[j])
        d = np.minimum(d, np.linalg.norm(X[valid] - X[valid[j]], axis=1))
    return chosen


def main():
    header, rows = load(sys.argv[1])
    X, G = analyse(header, rows)
    valid = [i for i in range(len(rows)) if not np.isnan(G[i]).any()]
    allidx = np.array(valid)
    gscore = dict(zip(valid, score(G, allidx, G[allidx])))
    rng = random.Random(1)

    cand = spread(X, valid, 12, rng)
    pick = choose(G, cand)
    rnd = rng.sample(valid, min(12, len(valid)))
    rpick = choose(G, rnd)
    best = min(valid, key=lambda i: gscore[i])

    sp, sr, sb = gscore[pick], gscore[rpick], gscore[best]
    # average random behaviour
    avg = np.mean([gscore[choose(G, rng.sample(valid, min(12, len(valid))))]
                   for _ in range(200)])

    print("Score = mean of min-max normalised goals over all rows (0 best, 1 worst).")
    print(f"Our picker (looked at 12 rows), row {pick}: {sp:.4f}")
    print(f"12 random rows, best of them, row {rpick}: {sr:.4f} "
          f"(average over 200 random draws: {avg:.4f})")
    print(f"Best plan in whole set, row {best}: {sb:.4f}")
    pct = 100.0 * sum(gscore[i] < sp for i in valid) / len(valid)
    print(f"Only {pct:.1f}% of all plans beat our pick.")

    vals = {"picker": sp, "random": sr, "best": sb}
    distinct = sorted({round(v, 9) for v in vals.values()})
    ranks = {k: distinct.index(round(v, 9)) for k, v in vals.items()}
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
