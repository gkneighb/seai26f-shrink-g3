import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return feats, goals


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    feats, goals = roles(header)
    n = len(rows)
    # per-column kind: numeric if upper-case first letter and parses
    cats = {i: {} for i in feats}

    def encode(r):
        out = []
        for i in feats:
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                out.append(np.nan)
                continue
            x = tofloat(v)
            if header[i][0].isupper() and x is not None:
                out.append(x)
            else:
                d = cats[i]
                if v not in d:
                    d[v] = len(d)
                out.append(float(d[v]))
        return out

    X = np.array([encode(r) for r in rows], dtype=float) if n else np.zeros((0, 0))
    G = np.full((n, len(goals)), np.nan)
    for k, r in enumerate(rows):
        for j, gi in enumerate(goals):
            x = tofloat(r[gi]) if gi < len(r) else None
            if x is not None:
                G[k, j] = x

    flagged = []
    warm = 12
    model = None
    thr = None
    last_fit = 0
    for t in range(n):
        if t >= warm:
            if model is None or t - last_fit >= max(1, t // 15):
                Xh = X[:t]
                med = np.nanmedian(np.where(np.isfinite(Xh), Xh, np.nan), axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                Xf = np.where(np.isfinite(Xh), Xh, med)
                Gh = G[:t]
                ranks = np.full(Gh.shape, np.nan)
                for j in range(Gh.shape[1]):
                    col = Gh[:, j]
                    ok = np.isfinite(col)
                    if ok.sum() > 0:
                        order = col[ok].argsort().argsort() / max(1, ok.sum() - 1)
                        ranks[ok, j] = order
                score = np.nanmean(np.where(np.isfinite(ranks), ranks, np.nan), axis=1) \
                    if ranks.shape[1] else np.zeros(t)
                good = np.isfinite(score)
                if good.sum() >= warm:
                    m = RandomForestRegressor(n_estimators=200, oob_score=True,
                                              min_samples_leaf=2, random_state=0, n_jobs=-1)
                    m.fit(Xf[good], score[good])
                    oob = m.oob_prediction_
                    ok = np.isfinite(oob)
                    thr = np.quantile(oob[ok], 0.25) if ok.any() else None
                    model = (m, med)
                    last_fit = t
            if model is not None and thr is not None:
                m, med = model
                x = np.where(np.isfinite(X[t]), X[t], med).reshape(1, -1)
                if m.predict(x)[0] <= thr:
                    flagged.append(t)

    print(f"Processed {n} plans as they arrived; flagged {len(flagged)} as likely top-quarter.")
    print("Flagged plan rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        print('RESULT {"flagged": []}')
    else:
        run(sys.argv[1])
