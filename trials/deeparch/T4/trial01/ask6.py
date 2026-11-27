import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, GOAL
from ask4 import row_features


def analyse(path, a, b):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = np.array([row_features(r, feat_idx) for r in rows], float)
    ys = [parse_float(r[gi]) if len(r) > gi else None for r in rows]
    train = [i for i, y in enumerate(ys) if y is not None and i not in (a, b)]
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(X[train], np.array([ys[i] for i in train]))

    def bill(i):
        if ys[i] is not None:
            return ys[i], "actual"
        return float(model.predict(X[[i]])[0]), "predicted"

    ba, ka = bill(a)
    bb, kb = bill(b)
    better = "a" if ba <= bb else "b"
    print(f"Row {a} (a): {ka} bill {ba:.4g}")
    print(f"Row {b} (b): {kb} bill {bb:.4g}")
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Launch row {win}: it has the lower bill by {abs(ba - bb):.4g}.")

    effects = []
    for k, j in enumerate(feat_idx):
        va = rows[a][j].strip() if j < len(rows[a]) else ""
        vb = rows[b][j].strip() if j < len(rows[b]) else ""
        if va == vb:
            continue
        xw, xl = X[win].copy(), X[lose].copy()
        xw_sw, xl_sw = xw.copy(), xl.copy()
        xw_sw[k] = xl[k]
        xl_sw[k] = xw[k]
        preds = model.predict(np.array([xw, xw_sw, xl, xl_sw]))
        # benefit of winner's value for this column (negative = lowers cost)
        d = ((preds[1] - preds[0]) + (preds[2] - preds[3])) / 2.0
        effects.append((d, header[j], va, vb))
    effects.sort(key=lambda t: -t[0])
    good = [e for e in effects if e[0] > 0][:3]
    if not good:
        good = effects[:3]
    reasons = []
    print("Main differences favouring the chosen config (estimated bill saving):")
    for d, name, va, vb in good:
        reasons.append({"column": name, "a": va, "b": vb})
        print(f"  {name}: a={va}, b={vb}, est. effect {d:.4g}")
    return better, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = analyse(path, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
