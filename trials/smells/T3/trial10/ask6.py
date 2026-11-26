import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return float("nan")


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if not h.endswith("+") and not h.endswith("-")
             and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[num(r[i]) if i < len(r) else float("nan") for i in feats] for r in rows])
    G = np.array([[num(r[i]) for i in goals] for r in rows])
    G = np.nan_to_num(G, nan=0.0)
    y = G.mean(axis=1)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xf = np.where(np.isnan(X), med, X)

    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(Xf, y)
    pred = model.predict(Xf)
    imp = model.feature_importances_
    std = Xf.std(axis=0)
    std = np.where(std == 0, 1, std)

    if y[a] != y[b]:
        better = "a" if y[a] > y[b] else "b"
    else:
        better = "a" if pred[a] >= pred[b] else "b"

    scores = []
    for k, i in enumerate(feats):
        d = abs(Xf[a, k] - Xf[b, k]) / std[k]
        if d > 0:
            scores.append((imp[k] * d, k))
    scores.sort(reverse=True)
    top = scores[:4]

    print("Row a (%d): %s" % (a, ", ".join("%s=%s" % (header[i], rows[a][i]) for i in goals)))
    print("Row b (%d): %s" % (b, ", ".join("%s=%s" % (header[i], rows[b][i]) for i in goals)))
    print("Row %s is the more smelly one (higher is better for the client)." % better)
    print("Main differences driving the flag (model-weighted):")
    reasons = []
    for _, k in top:
        i = feats[k]
        print("  %s: a=%s b=%s" % (header[i], rows[a][i], rows[b][i]))
        reasons.append({"column": header[i], "a": rows[a][i], "b": rows[b][i]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
