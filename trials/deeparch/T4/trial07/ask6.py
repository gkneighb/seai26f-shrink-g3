import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def feature_vec(r, feat_idx, n):
    if len(r) < n:
        r = list(r) + ["?"] * (n - len(r))
    return [to_float(r[i]) for i in feat_idx]


def analyse(header, rows, a, b):
    n = len(header)
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    X, y = [], []
    for r in rows:
        rr = list(r) + ["?"] * (n - len(r)) if len(r) < n else r
        v = to_float(rr[gi])
        if v is not None:
            X.append(feature_vec(rr, feat_idx, n))
            y.append(v)
    medians = []
    for j in range(len(feat_idx)):
        col = [x[j] for x in X if x[j] is not None]
        medians.append(float(np.median(col)) if col else 0.0)

    def imp(x):
        return [medians[j] if v is None else v for j, v in enumerate(x)]

    from sklearn.ensemble import RandomForestRegressor
    model = None
    if len(y) >= 5:
        model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
        model.fit(np.array([imp(x) for x in X], dtype=float), np.array(y))
    ymean = float(np.mean(y)) if y else 0.0

    def pred(x):
        if model is None:
            return ymean
        return float(model.predict(np.array([imp(x)], dtype=float))[0])

    ra, rb = rows[a], rows[b]
    xa, xb = feature_vec(ra, feat_idx, n), feature_vec(rb, feat_idx, n)
    pa, pb = pred(xa), pred(xb)
    acta = to_float(ra[gi]) if len(ra) > gi else None
    actb = to_float(rb[gi]) if len(rb) > gi else None
    va = acta if acta is not None else pa
    vb = actb if actb is not None else pb

    # per-feature effect on prediction when swapping a's value for b's
    effects = []
    for j, ci in enumerate(feat_idx):
        sa = ra[ci].strip() if len(ra) > ci else "?"
        sb = rb[ci].strip() if len(rb) > ci else "?"
        if sa == sb:
            continue
        xa2 = list(xa)
        xa2[j] = xb[j]
        xb2 = list(xb)
        xb2[j] = xa[j]
        eff = ((pred(xa2) - pa) + (pb - pred(xb2))) / 2.0  # moving a toward b
        imp_j = float(model.feature_importances_[j]) if model is not None else 0.0
        effects.append((abs(eff), imp_j, header[ci], ra[ci], rb[ci]))
    effects.sort(key=lambda t: (-t[0], -t[1]))
    return va, vb, pa, pb, acta, actb, effects


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    va, vb, pa, pb, acta, actb, effects = analyse(header, rows, a, b)
    better = "a" if va <= vb else "b"
    print(f"Row a = {a}: {'actual' if acta is not None else 'estimated'} bill {va:.4f}"
          f" (model estimate {pa:.4f})")
    print(f"Row b = {b}: {'actual' if actb is not None else 'estimated'} bill {vb:.4f}"
          f" (model estimate {pb:.4f})")
    cheaper = a if better == "a" else b
    print(f"Launch row {cheaper} ({better}): it has the lower expected {GOAL} bill.")
    top = effects[:3]
    reasons = []
    print("Settings that differ and matter most to the bill:")
    for eff, im, name, sa, sb in top:
        print(f"  {name}: row a = {sa}, row b = {sb} (model effect {eff:.4f})")
        reasons.append({"column": name, "a": sa, "b": sb})
    if not top:
        print("  No settings differ.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
