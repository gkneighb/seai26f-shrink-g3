import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, build_features, GOAL


def find_strange(path, subset=None, k=5):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    header, rows = load(path)
    gi = header.index(GOAL)
    valid = [i for i, r in enumerate(rows) if r and not all(c.strip() == "" for c in r)]
    if subset:
        s = set(subset)
        valid = [i for i in valid if i in s]
    lab = [i for i in valid if goal_value(rows[i], gi) is not None]
    if len(lab) < 6:
        print("Not enough rows with a bill.")
        return []

    X = build_features(header, rows, gi)
    y = np.array([goal_value(rows[i], gi) for i in lab])
    use_log = bool(np.all(y > 0))
    yt = np.log(y) if use_log else y
    XL = X[lab]

    # out-of-fold predictions: a row's bill is judged by a model that never saw it
    pred = np.zeros(len(lab))
    nf = min(10, len(lab))
    kf = KFold(n_splits=nf, shuffle=True, random_state=0)
    for tr, te in kf.split(XL):
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
        m.fit(XL[tr], yt[tr])
        pred[te] = m.predict(XL[te])

    resid = yt - pred
    med = np.median(resid)
    mad = np.median(np.abs(resid - med))
    scale = 1.4826 * mad if mad > 0 else (resid.std() or 1.0)
    score = np.abs(resid - med) / scale

    order = np.argsort(-score, kind="mergesort")[:k]
    strange = [int(lab[j]) for j in order]
    print(f"Checked {len(lab)} runs: each bill compared with what a model trained on the other runs "
          f"expects from the settings{' (log scale)' if use_log else ''}.")
    print("Runs whose bill fits their settings worst, strangest first:")
    for j in order:
        p = float(np.exp(pred[j])) if use_log else float(pred[j])
        side = "higher" if resid[j] > med else "lower"
        print(f"  row {lab[j]}: bill {y[j]:.4g}, expected about {p:.4g} ({side} than expected), score {score[j]:.1f}")
    return strange


def main(path, subset=None):
    strange = find_strange(path, subset)
    print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
