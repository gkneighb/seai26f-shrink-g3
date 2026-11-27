import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    goals, inputs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        else:
            inputs.append(i)
    # goal matrix (all minimised unless '+': negate)
    G = np.full((len(rows), len(goals)), np.nan)
    for r, row in enumerate(rows):
        for k, c in enumerate(goals):
            try:
                v = float(row[c])
                G[r, k] = v if header[c].endswith("-") else -v
            except (ValueError, IndexError):
                pass
    cols = []
    for c in inputs:
        vals = [row[c] if c < len(row) else "?" for row in rows]
        if header[c][0].isupper():
            col = []
            for v in vals:
                try:
                    col.append(float(v))
                except ValueError:
                    col.append(np.nan)
            col = np.array(col)
        else:
            cats = {}
            col = np.array([np.nan if v == "?" else cats.setdefault(v, len(cats)) for v in vals], float)
        if np.all(np.isnan(col)):
            continue
        col = np.where(np.isnan(col), np.nanmedian(col), col)
        cols.append(col)
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return G, X


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return ((G - lo) / span).mean(axis=1)


def picker(S, X, valid, budget=12, seed=1):
    rng = random.Random(seed)
    valid = list(valid)
    first = rng.sample(valid, budget // 2)
    seen = set(first)
    try:
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=200, random_state=seed)
        m.fit(X[first], S[first])
        rest = [i for i in valid if i not in seen]
        pred = m.predict(X[rest])
        order = np.argsort(pred)
        second = [rest[j] for j in order[:budget - len(first)]]
    except Exception:
        rest = [i for i in valid if i not in seen]
        second = rng.sample(rest, budget - len(first))
    chosen = first + second
    best = min(chosen, key=lambda i: S[i])
    return best, chosen


def dense_ranks(vals, tol):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0] * len(vals)
    rank = 0
    start = vals[order[0]]
    for i in order:
        if vals[i] - start > tol:
            rank += 1
            start = vals[i]
        ranks[i] = rank
    return ranks


def main():
    header, rows = load(sys.argv[1])
    G, X = build(header, rows)
    ok = ~np.isnan(G).any(axis=1)
    S = np.where(ok, 0.0, np.nan)
    S = np.full(len(rows), np.nan)
    S[ok] = scores(G[ok] if False else np.where(ok[:, None], G, np.nanmean(G, axis=0)))[ok]
    valid = [i for i in range(len(rows)) if ok[i]]

    pick, chosen = picker(S, X, valid)
    rng = random.Random(12345)
    rand = rng.sample(valid, min(12, len(valid)))
    rbest = min(rand, key=lambda i: S[i])
    best = min(valid, key=lambda i: S[i])

    vals = [S[pick], S[rbest], S[best]]
    tol = 0.35 * float(np.std(S[valid]))
    rk = dense_ranks(vals, tol)

    names = [h for h in header if h.endswith("-") or h.endswith("+")]
    print("Score = mean of min-max normalised goals (%s); lower is better." % ", ".join(names))
    print("Picker looked at 12 rows: %s" % sorted(chosen))
    for label, i, r in (("My picker", pick, rk[0]), ("Best of 12 random", rbest, rk[1]), ("Best in whole set", best, rk[2])):
        print("%-18s row %-5d score %.4f rank %d  goals %s" % (label, i, S[i], r, [round(float(x), 2) for x in G[i]]))
    print("Ranks share a value when scores differ by less than %.4f." % tol)
    print("RESULT " + json.dumps({"ranks": {"picker": rk[0], "random": rk[1], "best": rk[2]}, "pick": int(pick)}))


if __name__ == "__main__":
    main()
