import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, build_features

GOAL = "Aws-theano-"


def compare_rows(path, a, b):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = build_features(header, rows, feat)
    known, y = [], []
    for i, r in enumerate(rows):
        v = parse_float(r[gi]) if gi < len(r) else None
        if v is not None:
            known.append(i)
            y.append(v)
    model = None
    if len(known) >= 3:
        model = RandomForestRegressor(n_estimators=300, random_state=0).fit(
            X[known], np.array(y))

    def bill(i):
        v = parse_float(rows[i][gi]) if gi < len(rows[i]) else None
        if v is not None:
            return v, True
        if model is not None:
            return float(model.predict(X[i:i + 1])[0]), False
        return 0.0, False

    ba, ka = bill(a)
    bb, kb = bill(b)
    better = "a" if ba <= bb else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    contribs = []
    for k, j in enumerate(feat):
        va = rows[a][j].strip() if j < len(rows[a]) else "?"
        vb = rows[b][j].strip() if j < len(rows[b]) else "?"
        if va == vb:
            continue
        if model is not None:
            x = X[lose:lose + 1].copy()
            base = model.predict(x)[0]
            x[0, k] = X[win, k]
            gain = base - model.predict(x)[0]
        else:
            gain = 0.0
        contribs.append((gain, k, j, va, vb))
    contribs.sort(key=lambda t: -t[0])
    chosen = [c for c in contribs if c[0] > 0][:3]
    if not chosen:
        chosen = contribs[:3]

    print(f"Row {a}: bill {rows[a][gi].strip() if ka else 'unknown'}"
          f"{'' if ka else f' (estimated {ba:.4f})'}")
    print(f"Row {b}: bill {rows[b][gi].strip() if kb else 'unknown'}"
          f"{'' if kb else f' (estimated {bb:.4f})'}")
    name = f"row {a}" if better == "a" else f"row {b}"
    print(f"Launch {name}: it has the lower expected training bill.")
    print("Main differences driving the cost:")
    reasons = []
    for gain, k, j, va, vb in chosen:
        print(f"  {header[j]}: row {a} = {va}, row {b} = {vb}")
        reasons.append({"column": header[j], "a": va, "b": vb})
    return better, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = compare_rows(path, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
