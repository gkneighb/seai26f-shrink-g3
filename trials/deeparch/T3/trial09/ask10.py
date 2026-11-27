import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def prep(header, rows):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = header.index("Aws-theano-") if "Aws-theano-" in header else goal_idx[0]
    feat = [i for i, h in enumerate(header)
            if i != gi and i not in goal_idx and not h.endswith("X")]
    X = np.full((len(rows), len(feat)), np.nan)
    y = np.full(len(rows), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(feat):
            try:
                v = row[c].strip()
                X[r, j] = np.nan if v == "?" or v == "" else float(v)
            except (ValueError, IndexError):
                pass
        try:
            v = row[gi].strip()
            y[r] = np.nan if v == "?" or v == "" else float(v)
        except (ValueError, IndexError):
            pass
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return X, y


def picker(X, y, valid, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    valid = list(valid)
    init = min(6, budget)
    seen = rng.sample(valid, min(init, len(valid)))
    while len(seen) < min(budget, len(valid)):
        m = RandomForestRegressor(n_estimators=100, random_state=seed)
        m.fit(X[seen], y[seen])
        rest = [i for i in valid if i not in set(seen)]
        pred = m.predict(X[rest])
        seen.append(rest[int(np.argmin(pred))])
    best = min(seen, key=lambda i: y[i])
    return best, seen


def dense_ranks(vals):
    u = sorted(set(vals.values()))
    return {k: u.index(v) for k, v in vals.items()}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = prep(header, rows)
    valid = [i for i in range(len(rows)) if not np.isnan(y[i])]
    pick, seen = picker(X, y, valid)
    rnd = random.Random(12345).sample(valid, min(12, len(valid)))
    rbest = min(rnd, key=lambda i: y[i])
    best = min(valid, key=lambda i: y[i])
    vals = {"picker": float(y[pick]), "random": float(y[rbest]), "best": float(y[best])}
    ranks = dense_ranks(vals)
    print("Goal: Aws-theano- (training bill, lower is better)")
    print(f"Our picker (12 evaluated configs): best bill {vals['picker']:.6g} at row {pick}")
    print(f"12 random configs: best bill {vals['random']:.6g} at row {rbest}")
    print(f"Cheapest config ever seen: bill {vals['best']:.6g} at row {best}")
    if vals["picker"] <= vals["random"]:
        print("Our twelve match or beat the random twelve.")
    else:
        print("Our twelve did not beat the random twelve this time.")
    if pick == best or vals["picker"] == vals["best"]:
        print("Our pick matches the cheapest config seen.")
    else:
        print(f"Our pick is {vals['picker'] - vals['best']:.6g} above the cheapest config.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
