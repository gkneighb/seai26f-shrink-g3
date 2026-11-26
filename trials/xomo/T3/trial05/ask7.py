import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    feat_idx, goal_idx = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goal_idx.append(i)
        else:
            feat_idx.append(i)
    cols = []
    for i in feat_idx:
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        if header[i][0].isupper():
            vals = []
            for v in raw:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(np.nan)
        else:
            cats = {}
            vals = []
            for v in raw:
                if v == "?":
                    vals.append(np.nan)
                else:
                    vals.append(float(cats.setdefault(v, len(cats))))
        a = np.array(vals, dtype=float)
        if np.all(np.isnan(a)):
            a = np.zeros(len(a))
        a[np.isnan(a)] = np.nanmedian(a)
        lo, hi = a.min(), a.max()
        a = (a - lo) / (hi - lo) if hi > lo else np.zeros(len(a))
        cols.append(a)
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return X, goal_idx


def get_goals(header, rows, r, goal_idx):
    out = []
    for i in goal_idx:
        try:
            v = float(rows[r][i])
        except (ValueError, IndexError):
            v = np.nan
        if header[i].endswith("+"):
            v = -v
        out.append(v)
    return out


def scores(G):
    G = np.array(G, dtype=float)
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi > lo, hi - lo, 1)
    N = (G - lo) / rng
    N = np.where(np.isnan(N), 1.0, N)
    return N.mean(axis=1)  # lower better


def main():
    from sklearn.ensemble import RandomForestRegressor
    path = sys.argv[1]
    header, rows = load(path)
    X, goal_idx = build(header, rows)
    n = len(rows)
    cand = list(range(n))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:] if 0 <= int(a) < n]
            if sel:
                cand = sel
        except ValueError:
            pass
    budget = min(12, len(cand))
    Xc = X[cand]
    labelled, G = [], []

    def look(k):
        labelled.append(k)
        G.append(get_goals(header, rows, cand[k], goal_idx))

    # initial: farthest-first from centroid-nearest point
    n0 = min(5, budget)
    c = Xc.mean(axis=0)
    first = int(np.argmin(((Xc - c) ** 2).sum(1)))
    look(first)
    while len(labelled) < n0:
        d = np.min(((Xc[:, None, :] - Xc[labelled][None, :, :]) ** 2).sum(2), axis=1)
        d[labelled] = -1
        look(int(np.argmax(d)))

    while len(labelled) < budget:
        y = scores(G)
        rf = RandomForestRegressor(n_estimators=100, random_state=len(labelled), min_samples_leaf=1)
        rf.fit(Xc[labelled], y)
        preds = np.array([t.predict(Xc) for t in rf.estimators_])
        mu, sd = preds.mean(0), preds.std(0)
        acq = mu - 0.5 * sd
        acq[labelled] = np.inf
        look(int(np.argmin(acq)))

    y = scores(G)
    rf = RandomForestRegressor(n_estimators=200, random_state=0)
    rf.fit(Xc[labelled], y)
    pred = rf.predict(Xc)
    final = pred.copy()
    for k, s in zip(labelled, y):
        final[k] = s
    order = np.argsort(final, kind="stable")[:12]
    picks = [cand[int(k)] for k in order]
    lab_rows = [cand[k] for k in labelled]

    print("Looked at goals of %d plans; recommended plans for review (best first):" % len(lab_rows))
    print(picks)
    print("RESULT " + json.dumps({"labelled": lab_rows, "picks": picks}))


if __name__ == "__main__":
    main()
