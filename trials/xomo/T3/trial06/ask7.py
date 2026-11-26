import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def build(header, rows):
    feats, goals, gdir = [], [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
            gdir.append(1 if h.endswith("-") else -1)
        else:
            feats.append(i)
    cols = []
    for i in feats:
        vals = [(r[i].strip() if i < len(r) else "?") for r in rows]
        num, ok = [], True
        for v in vals:
            if v == "?" or v == "":
                num.append(np.nan)
                continue
            try:
                num.append(float(v))
            except ValueError:
                ok = False
                break
        if not ok:
            cats = {}
            num = []
            for v in vals:
                if v in ("?", ""):
                    num.append(np.nan)
                else:
                    num.append(float(cats.setdefault(v, len(cats))))
        a = np.array(num, float)
        if np.all(np.isnan(a)):
            continue
        a = np.where(np.isnan(a), np.nanmedian(a), a)
        sd = a.std()
        if sd == 0:
            continue
        cols.append((a - a.mean()) / sd)
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return X, goals, gdir


def goal_vals(rows, i, goals, gdir):
    out = []
    for g, d in zip(goals, gdir):
        try:
            out.append(d * float(rows[i][g]))
        except (ValueError, IndexError):
            out.append(np.nan)
    return np.array(out)


def scores(G):
    G = np.array(G, float)
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    N = (G - lo) / rng
    N = np.where(np.isnan(N), 1.0, N)
    return N.mean(axis=1)  # lower is better


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    X, goals, gdir = build(header, rows)
    budget = min(12, n)
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor

    k = min(5, budget)
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(X)
    labelled = []
    for c in range(k):
        d = np.linalg.norm(X - km.cluster_centers_[c], axis=1)
        for j in np.argsort(d):
            if int(j) not in labelled:
                labelled.append(int(j))
                break
    G = {i: goal_vals(rows, i, goals, gdir) for i in labelled}

    while len(labelled) < budget:
        s = scores([G[i] for i in labelled])
        m = RandomForestRegressor(n_estimators=100, random_state=0).fit(X[labelled], s)
        pred = m.predict(X)
        best = None
        for j in np.argsort(pred):
            if int(j) not in G:
                best = int(j)
                break
        if best is None:
            break
        labelled.append(best)
        G[best] = goal_vals(rows, best, goals, gdir)

    s = scores([G[i] for i in labelled])
    m = RandomForestRegressor(n_estimators=100, random_state=0).fit(X[labelled], s)
    pred = m.predict(X)
    actual = dict(zip(labelled, s))
    # combined ranking: actual score for labelled, predicted for others
    ranked = sorted(range(n), key=lambda i: actual[i] if i in actual else pred[i])
    picks = [int(i) for i in ranked[:12]]
    print("Recommended plans to send for full review (best first):", picks)
    print("Plans whose goals were inspected:", labelled)
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
