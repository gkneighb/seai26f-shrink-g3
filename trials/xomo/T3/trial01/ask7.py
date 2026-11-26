import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    cols = []
    for j in feats:
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        vals = [v for v in raw if v != "?"]
        numeric = header[j][0].isupper()
        if numeric:
            try:
                [float(v) for v in vals]
            except ValueError:
                numeric = False
        if numeric:
            nums = [float(v) for v in vals]
            med = float(np.median(nums)) if nums else 0.0
            c = np.array([float(v) if v != "?" else med for v in raw])
            rng = c.max() - c.min()
            if rng > 0:
                cols.append((c - c.min()) / rng)
        else:
            cats = sorted(set(vals))
            if len(cats) > 1:
                for cat in cats:
                    cols.append(np.array([1.0 if v == cat else 0.0 for v in raw]))
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return X, goals


def goal_values(header, rows, goals, i):
    out = []
    for g in goals:
        try:
            v = float(rows[i][g])
        except (ValueError, IndexError):
            v = float("nan")
        out.append(v)
    return out


def scores(header, goals, G):
    G = np.array(G, dtype=float)
    s = np.zeros(len(G))
    for k, g in enumerate(goals):
        col = G[:, k]
        good = col[~np.isnan(col)]
        if len(good) == 0:
            continue
        lo, hi = good.min(), good.max()
        rng = hi - lo if hi > lo else 1.0
        n = (np.where(np.isnan(col), hi, col) - lo) / rng
        if header[g].endswith("+"):
            n = 1 - n
        s += n ** 2
    return np.sqrt(s / len(goals))  # lower is better


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, goals = build(header, rows)
    n = len(rows)
    cand = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < n:
                    sel.append(int(t))
        if sel:
            cand = sorted(set(sel))
    budget = min(12, len(cand))
    n_init = min(6, budget)

    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor

    Xc = X[cand]
    km = KMeans(n_clusters=n_init, n_init=5, random_state=0).fit(Xc)
    labelled = []
    for k in range(n_init):
        idx = np.where(km.labels_ == k)[0]
        if len(idx) == 0:
            continue
        d = np.linalg.norm(Xc[idx] - km.cluster_centers_[k], axis=1)
        r = cand[idx[np.argmin(d)]]
        if r not in labelled:
            labelled.append(r)
    for r in cand:
        if len(labelled) >= n_init:
            break
        if r not in labelled:
            labelled.append(r)

    G = [goal_values(header, rows, goals, i) for i in labelled]
    while len(labelled) < budget:
        s = scores(header, goals, G)
        rf = RandomForestRegressor(n_estimators=200, random_state=0)
        rf.fit(X[labelled], s)
        rest = [r for r in cand if r not in labelled]
        if not rest:
            break
        preds = np.column_stack([t.predict(X[rest]) for t in rf.estimators_])
        mu = preds.mean(axis=1)
        sd = preds.std(axis=1)
        acq = mu - 0.5 * sd
        r = rest[int(np.argmin(acq))]
        labelled.append(r)
        G.append(goal_values(header, rows, goals, r))

    s = scores(header, goals, G)
    order = [labelled[i] for i in np.argsort(s)]
    picks = list(order)
    if len(picks) < 12:
        rf = RandomForestRegressor(n_estimators=200, random_state=0)
        rf.fit(X[labelled], s)
        rest = [r for r in cand if r not in labelled]
        if rest:
            p = rf.predict(X[rest])
            for i in np.argsort(p):
                if len(picks) >= 12:
                    break
                picks.append(rest[i])

    print("Send these plans for cost review (best first):", picks)
    print("Goals were examined for only these rows:", labelled)
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
