import sys, csv, json
import numpy as np


def parse(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    low = v.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[parse(r[i]) if i < len(r) else np.nan for i in feats] for r in rows], float)
    G = np.array([[parse(r[i]) if i < len(r) else np.nan for i in goals] for r in rows], float)
    sign = np.array([1.0 if header[i].endswith("+") else -1.0 for i in goals])
    G = np.nan_to_num(G, nan=0.0) * sign
    score = G.sum(axis=1)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.nan_to_num(med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X, score


def picker(X, score, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    n = len(score)
    rng = np.random.RandomState(seed)
    budget = min(budget, n)
    first = min(6, budget)
    labeled = list(rng.choice(n, first, replace=False))
    while len(labeled) < budget:
        ys = score[labeled]
        rest = [i for i in range(n) if i not in set(labeled)]
        if not rest:
            break
        if ys.max() == ys.min():
            nxt = int(rng.choice(rest))
            labeled.append(nxt)
            continue
        m = RandomForestRegressor(n_estimators=100, random_state=seed)
        m.fit(X[labeled], ys)
        p = m.predict(X[rest])
        k = min(2, budget - len(labeled))
        for j in np.argsort(-p)[:k]:
            labeled.append(rest[j])
    best = max(labeled, key=lambda i: score[i])
    return int(best), labeled


def main():
    header, rows = load(sys.argv[1])
    X, score = build(header, rows)
    n = len(score)
    pick, labeled = picker(X, score)
    rng = np.random.RandomState(1)
    rand_rows = rng.choice(n, min(12, n), replace=False)
    rand_score = score[rand_rows].max()
    best_row = int(np.argmax(score))
    vals = {"picker": score[pick], "random": rand_score, "best": score[best_row]}
    ranks = {k: int(sum(1 for u in set(vals.values()) if u > v)) for k, v in vals.items()}
    print(f"Rows: {n}; smell score = Is_LM+ plus Is_FE+ (max 2).")
    print(f"Picker inspected {len(labeled)} rows and chose row {pick} with score {vals['picker']}.")
    print(f"Best of 12 random rows: score {rand_score}.")
    print(f"Best row in codebase: row {best_row} with score {vals['best']}.")
    print(f"Share of smelly rows overall: {np.mean(score > 0):.2%}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
