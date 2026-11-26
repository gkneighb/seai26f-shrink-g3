import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def tofloat(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    cols = []
    for i in feats:
        c = np.array([tofloat(r[i]) if i < len(r) else np.nan for r in rows])
        if np.isnan(c).all():
            continue
        med = np.nanmedian(c)
        c = np.where(np.isnan(c), med, c)
        lo, hi = c.min(), c.max()
        if hi > lo:
            cols.append((c - lo) / (hi - lo))
    X = np.array(cols).T if cols else np.zeros((len(rows), 1))
    G = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in goals]
                  for r in rows])
    return X, G


def score(G, idx):
    sub = G[idx]
    lo = np.nanmin(sub, axis=0)
    hi = np.nanmax(sub, axis=0)
    span = np.where(hi > lo, hi - lo, 1)
    z = (sub - lo) / span
    z = np.where(np.isnan(z), 1.0, z)
    return z.mean(axis=1)


def run(path, subset=None):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    X, G = build(header, rows)
    n = len(rows)
    cand = list(range(n)) if subset is None else [s for s in subset if 0 <= s < n]
    budget = min(12, len(cand))
    rng = np.random.RandomState(1)
    # initial: farthest-point sampling
    lab = [cand[rng.randint(len(cand))]]
    while len(lab) < min(4, budget):
        d = np.min(((X[cand][:, None, :] - X[lab][None, :, :]) ** 2).sum(2), axis=1)
        lab.append(cand[int(np.argmax(d))])
    while len(lab) < budget:
        y = score(G, lab)
        m = RandomForestRegressor(n_estimators=100, random_state=1).fit(X[lab], y)
        rest = [c for c in cand if c not in lab]
        preds = np.array([t.predict(X[rest]) for t in m.estimators_])
        acq = preds.mean(0) - 0.5 * preds.std(0)
        lab.append(rest[int(np.argmin(acq))])
    y = score(G, lab)
    m = RandomForestRegressor(n_estimators=100, random_state=1).fit(X[lab], y)
    est = {c: float(v) for c, v in zip(cand, m.predict(X[cand]))}
    for c, v in zip(lab, y):
        est[c] = float(v)
    picks = sorted(cand, key=lambda c: est[c])[:12]
    print("Recommended plans for full cost review (best first):", picks)
    print("Goals were examined for", len(lab), "plans:", lab)
    print("RESULT " + json.dumps({"labelled": [int(i) for i in lab],
                                  "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    run(sys.argv[1], sub)
