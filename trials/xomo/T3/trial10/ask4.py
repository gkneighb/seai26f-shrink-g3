import sys
import csv
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            feats.append(i)
    return feats, goals


def to_num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def build_features(header, rows, feats):
    cols = []
    for i in feats:
        vals = [r[i] if i < len(r) else "?" for r in rows]
        numeric = header[i][0].isupper()
        if numeric:
            col = [to_num(v) if v != "?" else float("nan") for v in vals]
            if all(np.isnan(col)):
                continue
        else:
            uniq = {}
            for v in vals:
                if v != "?" and v not in uniq:
                    uniq[v] = len(uniq)
            if len(uniq) > max(1, len(rows) // 2):
                continue
            col = [uniq.get(v, float("nan")) for v in vals]
        cols.append(col)
    if not cols:
        return np.zeros((len(rows), 1))
    return np.array(cols, dtype=float).T


def scores(G):
    lo = G.min(axis=0)
    hi = G.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    N = (G - lo) / span
    return np.sqrt((N ** 2).mean(axis=1))


def run(path, show=None):
    header, rows = load(path)
    feats, goals = roles(header)
    X = build_features(header, rows, feats)
    G = np.array([[to_num(r[g]) if g < len(r) else float("nan") for g in goals]
                  for r in rows], dtype=float)
    n = len(rows)
    flagged = []
    model = None
    med = None
    last_train = 0
    hist_idx = []
    for k in range(n):
        decision = False
        if len(hist_idx) >= 12:
            h = np.array(hist_idx)
            if model is None or len(h) - last_train >= max(1, len(h) // 15):
                Xh = X[h]
                med = np.nanmedian(Xh, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                Xf = np.where(np.isnan(Xh), med, Xh)
                s = scores(G[h])
                model = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=2,
                                            random_state=0, n_jobs=1)
                model.fit(Xf, s)
                thr_scores = s
                last_train = len(h)
            x = np.where(np.isnan(X[k]), med, X[k]).reshape(1, -1)
            pred = model.predict(x)[0]
            s_now = scores(G[h])
            thr = np.quantile(s_now, 0.25)
            decision = bool(pred <= thr)
        if decision:
            flagged.append(k)
        if not np.isnan(G[k]).any():
            hist_idx.append(k)
    print("Rows flagged as likely top-quarter plans (judged on arrival, before goals known):")
    print(flagged)
    print("Flagged %d of %d rows." % (len(flagged), n))
    if show:
        for r in show:
            print("Row %d: %s" % (r, "flag" if r in flagged else "not flagged"))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    run(sys.argv[1], extra)
