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
            goals.append((i, 1 if h[-1] == "+" else -1))
        elif h.upper() == "DATA" or h == "DATA":
            continue
        else:
            feats.append(i)
    cols = []
    for i in feats:
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        if header[i][0].isupper():
            x = np.array([float(v) if v != "?" else np.nan for v in vals])
            med = np.nanmedian(x) if not np.all(np.isnan(x)) else 0.0
            x = np.where(np.isnan(x), med, x)
            cols.append(x)
        else:
            for c in sorted(set(vals)):
                cols.append(np.array([1.0 if v == c else 0.0 for v in vals]))
    X = np.array(cols).T if cols else np.zeros((len(rows), 1))
    sd = X.std(0)
    sd[sd == 0] = 1
    X = (X - X.mean(0)) / sd
    return X, goals


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, goals = build(header, rows)
    n = len(rows)
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit() and 0 <= int(a) < n]
    else:
        cand = list(range(n))
    cand = sorted(set(cand))

    cache = {}

    def look(i):
        if i not in cache:
            v = []
            for gi, sign in goals:
                try:
                    g = float(rows[i][gi])
                except Exception:
                    g = np.nan
                v.append(g if sign < 0 else -g)  # lower is better
            cache[i] = v
        return cache[i]

    def scores(idx):
        Y = np.array([look(i) for i in idx], float)
        Y = np.where(np.isnan(Y), np.nanmax(Y, 0) if len(Y) else 0, Y)
        lo, hi = Y.min(0), Y.max(0)
        rng = np.where(hi - lo == 0, 1, hi - lo)
        return ((Y - lo) / rng).mean(1)

    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor

    budget = 12
    k = min(6, len(cand))
    Xc = X[cand]
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(Xc)
    lab = []
    for c in range(k):
        d = np.linalg.norm(Xc - km.cluster_centers_[c], axis=1)
        for j in np.argsort(d):
            if cand[j] not in lab:
                lab.append(cand[j])
                break
    while len(lab) < min(budget, len(cand)):
        y = scores(lab)
        m = RandomForestRegressor(100, random_state=0).fit(X[lab], y)
        rest = [i for i in cand if i not in lab]
        p = m.predict(X[rest])
        lab.append(rest[int(np.argmin(p))])

    y = scores(lab)
    m = RandomForestRegressor(200, random_state=0).fit(X[lab], y)
    final = {}
    for i in cand:
        final[i] = float(y[lab.index(i)]) if i in lab else float(m.predict(X[[i]])[0])
    picks = sorted(cand, key=lambda i: (final[i], i))[:12]
    # ensure the best known (labelled) row is first
    best_lab = lab[int(np.argmin(y))]
    if best_lab not in picks:
        picks = [best_lab] + picks[:11]
    print("Send these %d plans for full cost review (best first): %s" % (len(picks), picks))
    print("Goals were examined for %d rows: %s" % (len(lab), lab))
    print("RESULT " + json.dumps({"labelled": lab, "picks": picks}))


if __name__ == "__main__":
    main()
