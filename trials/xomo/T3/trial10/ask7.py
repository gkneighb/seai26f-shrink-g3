import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def build(header, rows):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        elif h.upper() != "DATA" or True:
            feats.append(i)
    cols = []
    for i in feats:
        h = header[i]
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        if h[0].isupper():
            try:
                arr = np.array([np.nan if v == "?" else float(v) for v in vals])
            except ValueError:
                continue
            if np.all(np.isnan(arr)):
                continue
            arr = np.where(np.isnan(arr), np.nanmedian(arr), arr)
            sd = arr.std()
            if sd > 0:
                cols.append((arr - arr.mean()) / sd)
        else:
            cats = sorted(set(v for v in vals if v != "?"))
            if len(cats) > 30:
                continue
            for c in cats[:30]:
                cols.append(np.array([1.0 if v == c else 0.0 for v in vals]))
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return X, goals


def goal_vals(rows, idx, goals):
    out = []
    for g in goals:
        try:
            out.append(float(rows[idx][g]))
        except (ValueError, IndexError):
            out.append(np.nan)
    return out


def score(G):
    G = np.array(G, dtype=float)
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi - lo > 0, hi - lo, 1)
    N = (G - lo) / rng
    N = np.where(np.isnan(N), 1.0, N)
    return np.sqrt((N ** 2).sum(axis=1) / N.shape[1])


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    X, goals = build(header, rows)
    budget = min(12, n)
    n0 = min(6, budget)
    # diverse start: farthest-point sampling
    mean = X.mean(axis=0)
    first = int(np.argmin(((X - mean) ** 2).sum(axis=1)))
    lab = [first]
    d = ((X - X[first]) ** 2).sum(axis=1)
    while len(lab) < n0:
        j = int(np.argmax(d))
        lab.append(j)
        d = np.minimum(d, ((X - X[j]) ** 2).sum(axis=1))
    G = {i: goal_vals(rows, i, goals) for i in lab}

    from sklearn.ensemble import RandomForestRegressor
    while len(lab) < budget:
        s = score([G[i] for i in lab])
        model = RandomForestRegressor(n_estimators=100, random_state=0)
        model.fit(X[lab], s)
        pred = model.predict(X)
        pred[lab] = np.inf
        order = np.argsort(pred)
        j = int(order[0])
        lab.append(j)
        G[j] = goal_vals(rows, j, goals)

    s = score([G[i] for i in lab])
    ranked = [lab[k] for k in np.argsort(s, kind="stable")]
    print("Send these %d plans for full cost review (best first, by normalised "
          "distance to ideal on effort, months, defects, risks):" % len(ranked))
    for r in ranked:
        print("row", r, dict(zip([header[g] for g in goals], G[r])))
    print("RESULT " + json.dumps({"labelled": [int(i) for i in lab],
                                  "picks": [int(i) for i in ranked]}))


if __name__ == "__main__":
    main()
