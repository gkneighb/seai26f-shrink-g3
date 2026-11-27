import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    gdir = {i: (1 if header[i][-1] == "+" else -1) for i in goals}
    feats = []
    for i, h in enumerate(header):
        if i in goals or h.endswith("X"):
            continue
        feats.append(i)
    cols = []
    for i in feats:
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        nums = [num(v) if v != "?" else None for v in vals]
        known = [v for v, n in zip(vals, nums) if v != "?"]
        if known and all(num(v) is not None for v in known):
            arr = np.array([np.nan if n is None else n for n in nums])
            med = np.nanmedian(arr) if not np.all(np.isnan(arr)) else 0
            arr = np.where(np.isnan(arr), med, arr)
            cols.append(arr)
        else:
            cats = sorted(set(known))
            if len(cats) > 20:
                continue
            for c in cats:
                cols.append(np.array([1.0 if v == c else 0.0 for v in vals]))
    X = np.array(cols).T if cols else np.zeros((len(rows), 1))
    sd = X.std(0)
    sd[sd == 0] = 1
    X = (X - X.mean(0)) / sd
    return X, goals, gdir


def goal_matrix(rows, idxs, goals, gdir):
    out = []
    for r in idxs:
        out.append([(num(rows[r][g]) or 0.0) * (-gdir[g]) for g in goals])
    return np.array(out)  # lower is better


def scores(G):
    lo, hi = G.min(0), G.max(0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    N = (G - lo) / rng
    return np.sqrt((N ** 2).sum(1) / G.shape[1])


def run(path, subset):
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    X, goals, gdir = build(header, rows)
    pool = list(range(len(rows)))
    if subset:
        pool = [r for r in subset if 0 <= r < len(rows)] or pool
    budget = min(12, len(pool))
    k = min(6, budget)
    Xp = X[pool]
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xp)
    labelled = []
    for c in range(k):
        d = ((Xp - km.cluster_centers_[c]) ** 2).sum(1)
        for j in np.argsort(d):
            if pool[j] not in labelled:
                labelled.append(pool[j])
                break
    while len(labelled) < budget:
        G = goal_matrix(rows, labelled, goals, gdir)
        s = scores(G)
        m = RandomForestRegressor(n_estimators=100, random_state=0).fit(X[labelled], s)
        cand = [r for r in pool if r not in labelled]
        p = m.predict(X[cand])
        labelled.append(cand[int(np.argmin(p))])
    G = goal_matrix(rows, labelled, goals, gdir)
    s = scores(G)
    order = np.argsort(s)
    picks = [labelled[i] for i in order]
    print("Send these plans for full cost review (best first):")
    for i in order:
        print(f"row {labelled[i]}: score {s[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    sub = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    run(sys.argv[1], sub)
