import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def parse(header, rows):
    goal = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = goal[0]
    sign = 1.0 if header[gi].endswith("-") else -1.0
    feats = [i for i, h in enumerate(header)
             if i not in goal and not h.endswith("X")]
    y = []
    for r in rows:
        try:
            y.append(sign * float(r[gi]))
        except (ValueError, IndexError):
            y.append(float("nan"))
    X = np.full((len(rows), len(feats)), np.nan)
    for j, c in enumerate(feats):
        vals = [r[c] if c < len(r) else "?" for r in rows]
        try:
            X[:, j] = [float("nan") if v == "?" else float(v) for v in vals]
        except ValueError:
            cats = {}
            for k, v in enumerate(vals):
                if v == "?":
                    continue
                X[k, j] = cats.setdefault(v, len(cats))
        col = X[:, j]
        med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        col[np.isnan(col)] = med
    return X, np.array(y), header[gi]


def picker(X, y, valid, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    idx = list(valid)
    seen = rng.sample(idx, min(6, len(idx)))
    while len(seen) < min(budget, len(idx)):
        model = RandomForestRegressor(n_estimators=100, random_state=seed)
        model.fit(X[seen], y[seen])
        rest = [i for i in idx if i not in set(seen)]
        pred = model.predict(X[rest])
        order = np.argsort(pred)
        take = min(3, budget - len(seen))
        seen += [rest[k] for k in order[:take]]
    best = min(seen, key=lambda i: y[i])
    return best, seen


def dense_ranks(vals):
    uniq = sorted(set(vals.values()))
    return {k: uniq.index(v) for k, v in vals.items()}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y, gname = parse(header, rows)
    valid = [i for i in range(len(rows)) if not np.isnan(y[i])]
    pick, seen = picker(X, y, valid)
    rng = random.Random(12345)
    rnd = rng.sample(valid, min(12, len(valid)))
    rbest = min(rnd, key=lambda i: y[i])
    best = min(valid, key=lambda i: y[i])
    # y is sign-adjusted so lower is better; report original values
    sign = 1.0 if gname.endswith("-") else -1.0
    vals = {"picker": y[pick], "random": y[rbest], "best": y[best]}
    ranks = dense_ranks(vals)
    print(f"Goal: {gname} (lower is better), {len(valid)} usable rows")
    print(f"Picker (12 evaluated) chose row {pick}: {sign*y[pick]:.6g}")
    print(f"Best of 12 random rows: row {rbest}: {sign*y[rbest]:.6g}")
    print(f"Cheapest config ever seen: row {best}: {sign*y[best]:.6g}")
    print(f"Ranks (0 best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
