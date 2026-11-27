import csv
import sys
import json


def num(s):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        pass
    if s.lower() == "true":
        return 1.0
    if s.lower() == "false":
        return 0.0
    return float("nan")


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def analyse(path, a, b):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h[:1].isupper() and not h.endswith("X")]

    def goal_score(row):
        t = 0.0
        for i in goals:
            v = num(row[i])
            if v != v:
                v = 0.0
            t += v if header[i].endswith("+") else -v
        return t

    y = np.array([goal_score(r) for r in rows])
    X = np.array([[num(r[i]) for i in feats] for r in rows], dtype=float)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)

    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(X, y)
    pred = model.predict(X)

    sa, sb = y[a], y[b]
    if sa != sb:
        better = "a" if sa > sb else "b"
    else:
        better = "a" if pred[a] >= pred[b] else "b"

    std = X.std(axis=0)
    std[std == 0] = 1.0
    imp = model.feature_importances_
    scored = []
    for k, i in enumerate(feats):
        if rows[a][i] == rows[b][i]:
            continue
        d = abs(X[a, k] - X[b, k]) / std[k]
        scored.append((imp[k] * d, header[i], rows[a][i], rows[b][i]))
    scored.sort(reverse=True)
    top = scored[:5]

    print("Row a (%d): goal score %g, model estimate %.3f" % (a, sa, pred[a]))
    print("Row b (%d): goal score %g, model estimate %.3f" % (b, sb, pred[b]))
    print("Goals (%s): higher means more smelly, which is what the client wants to find."
          % ", ".join(header[i] for i in goals))
    print("Row %s is flagged more strongly." % better)
    print("Metrics that differ most and matter most to the model:")
    for _, name, va, vb in top:
        print("  %s: a=%s, b=%s" % (name, va, vb))

    reasons = [{"column": n, "a": va, "b": vb} for _, n, va, vb in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    analyse(path, a, b)


if __name__ == "__main__":
    main()
