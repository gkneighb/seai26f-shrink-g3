import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def to_num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyse(path, a, b):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    n = len(rows)
    X = np.array([[to_num(r[i]) if i < len(r) else float("nan") for i in feats] for r in rows])
    Y = np.array([[to_num(r[i]) if i < len(r) else float("nan") for i in goals] for r in rows])
    sign = np.array([1.0 if header[i].endswith("+") else -1.0 for i in goals])
    Y = np.nan_to_num(Y, nan=0.0) * sign
    score = Y.sum(axis=1)

    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)

    model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
    model.fit(Xf, Y)
    imp = model.feature_importances_
    pred = model.predict(Xf).dot(np.ones(len(goals)))

    sa, sb = score[a], score[b]
    if sa != sb:
        better = "a" if sa > sb else "b"
    else:
        better = "a" if pred[a] >= pred[b] else "b"

    std = Xf.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    diff = np.abs(Xf[a] - Xf[b]) / std
    weight = imp * diff
    order = [j for j in np.argsort(-weight) if weight[j] > 0][:4]

    print("Goals (higher is better): " + ", ".join(header[i] for i in goals))
    for name, idx in (("a", a), ("b", b)):
        print(f"Row {idx} ({name}): " + ", ".join(f"{header[i]}={rows[idx][i]}" for i in goals))
    print(f"Row {'a' if better == 'a' else 'b'} is better (more smell flags).")
    print("Main differing factors the author can act on:")
    reasons = []
    for j in order:
        col = feats[j]
        corr = 0.0
        if Xf[:, j].std() > 0 and score.std() > 0:
            corr = np.corrcoef(Xf[:, j], score)[0, 1]
        trend = "higher values tend to go with the smell" if corr > 0 else "lower values tend to go with the smell"
        va, vb = rows[a][col], rows[b][col]
        print(f"- {header[col]}: a={va}, b={vb} ({trend})")
        reasons.append({"column": header[col], "a": va, "b": vb})
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    res = analyse(path, a, b)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
