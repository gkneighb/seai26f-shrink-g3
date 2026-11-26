import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if any(c.strip() for c in r)]
    return header, rows


def num(v):
    try:
        return float(v)
    except ValueError:
        return np.nan


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    G = np.array([[num(r[i]) if i < len(r) else np.nan for i in goals] for r in rows])
    signs = np.array([1.0 if header[i].endswith("-") else -1.0 for i in goals])
    G = G * signs
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    span = np.where(hi - lo == 0, 1, hi - lo)
    score = np.nanmean((G - lo) / span, axis=1)
    score = np.where(np.isnan(score), np.inf, score)
    cols = []
    for i in feats:
        vals = np.array([num(r[i]) if i < len(r) else np.nan for r in rows])
        if np.isnan(vals).all():
            continue
        vals = np.where(np.isnan(vals), np.nanmedian(vals), vals)
        cols.append(vals)
    X = np.array(cols).T if cols else np.zeros((len(rows), 1))
    return X, score


def picker(X, score, k=12):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(1)
    n = len(score)
    idx = list(range(n))
    first = rng.sample(idx, min(6, n))
    seen = set(first)
    ok = [i for i in first if np.isfinite(score[i])]
    if len(ok) >= 3 and n > k:
        m = RandomForestRegressor(n_estimators=100, random_state=0)
        m.fit(X[ok], score[ok])
        pred = m.predict(X)
        order = [i for i in np.argsort(pred) if i not in seen]
        for i in order[:k - len(first)]:
            seen.add(int(i))
    else:
        for i in idx:
            if len(seen) >= k:
                break
            seen.add(i)
    seen = sorted(seen)
    best = min(seen, key=lambda i: score[i])
    return best, seen


def dense_ranks(scores, eps=0.01):
    order = sorted(scores, key=lambda k: scores[k])
    ranks = {}
    r = 0
    start = None
    for k in order:
        if start is None:
            start = scores[k]
        elif scores[k] - start > eps:
            r += 1
            start = scores[k]
        ranks[k] = r
    return ranks


def main():
    header, rows = load(sys.argv[1])
    X, score = build(header, rows)
    n = len(rows)
    pick, seen = picker(X, score)
    rr = random.Random(12345)
    rnd = rr.sample(range(n), min(12, n))
    rbest = min(rnd, key=lambda i: score[i])
    best = int(np.argmin(score))
    s = {"picker": float(score[pick]), "random": float(score[rbest]),
         "best": float(score[best])}
    ranks = dense_ranks(s)
    print(f"{n} rows; score = mean of normalised goals (0 best, 1 worst)")
    print(f"picker: looked at rows {seen}; chose row {pick}, score {s['picker']:.4f}")
    print(f"random: 12 random rows {sorted(rnd)}; best row {rbest}, score {s['random']:.4f}")
    print(f"best in whole set: row {best}, score {s['best']:.4f}")
    print(f"ranks (0 best, ties share): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
