import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return float("nan")


def main(path, a, b):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    header = [h.strip() for h in header]
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]

    def sign(i):
        return 1.0 if header[i].endswith("+") else -1.0

    def gscore(r):
        s = 0.0
        for i in goals:
            v = num(r[i]) if i < len(r) else float("nan")
            if v == v:
                s += sign(i) * v
        return s

    X = np.array([[num(r[i]) if i < len(r) else float("nan") for i in feats] for r in rows])
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    Y = np.array([[num(r[i]) if i < len(r) else float("nan") for i in goals] for r in rows])
    ok = ~np.isnan(Y).any(axis=1)

    model = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2, n_jobs=-1)
    model.fit(Xf[ok], Y[ok] * np.array([sign(i) for i in goals]))
    imp = model.feature_importances_
    pred = model.predict(Xf).sum(axis=1)

    sa, sb = gscore(rows[a]), gscore(rows[b])
    if sa != sb:
        better = "a" if sa > sb else "b"
        basis = "actual smell labels"
    else:
        better = "a" if pred[a] >= pred[b] else "b"
        basis = "model-predicted smell likelihood (labels tie)"

    sd = Xf.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    scored = []
    for k, i in enumerate(feats):
        if rows[a][i] == rows[b][i]:
            continue
        d = abs(Xf[a, k] - Xf[b, k]) / sd[k]
        scored.append((imp[k] * d, k, i))
    scored.sort(reverse=True)
    top = scored[:5]

    print("Row a = %d, row b = %d" % (a, b))
    for name, r in (("a", a), ("b", b)):
        print("Row %s goals: %s" % (name, ", ".join("%s=%s" % (header[i], rows[r][i]) for i in goals)))
    print("Row %s is more smelly (better for finding smells), based on %s." % (better, basis))
    print("Model scores: a=%.3f b=%.3f" % (pred[a], pred[b]))
    print("Main differing factors the author can act on:")
    reasons = []
    for _, k, i in top:
        va, vb = rows[a][i], rows[b][i]
        hi = "a" if Xf[a, k] > Xf[b, k] else "b"
        print("- %s: a=%s, b=%s (higher in %s; importance %.3f)" % (header[i], va, vb, hi, imp[k]))
        reasons.append({"column": header[i], "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
