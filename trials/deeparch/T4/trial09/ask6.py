import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, build_features, GOAL


def analyse(path, a, b):
    header, rows = load(path)
    gi = header.index(GOAL)
    X = build_features(header, rows, gi)
    cols = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    y = [to_float(r[gi]) if len(r) > gi else None for r in rows]

    train = [i for i, v in enumerate(y) if v is not None and i not in (a, b)]
    if len(train) < 3:
        train = [i for i, v in enumerate(y) if v is not None]
    if train:
        model = RandomForestRegressor(n_estimators=300, random_state=0)
        model.fit(X[train], np.array([y[i] for i in train]))
        f = lambda M: model.predict(np.atleast_2d(M))
    else:
        f = lambda M: np.zeros(len(np.atleast_2d(M)))

    pa, pb = float(f(X[a])[0]), float(f(X[b])[0])
    va = y[a] if y[a] is not None else pa
    vb = y[b] if y[b] is not None else pb
    better = "a" if va <= vb else "b"

    deltas = []
    for ci, j in enumerate(cols):
        ra = rows[a][j] if j < len(rows[a]) else "?"
        rb = rows[b][j] if j < len(rows[b]) else "?"
        if ra == rb:
            continue
        xa = X[a].copy()
        xa[ci] = X[b][ci]
        xb = X[b].copy()
        xb[ci] = X[a][ci]
        d = 0.5 * ((f(xa)[0] - pa) + (pb - f(xb)[0]))  # effect of moving a -> b
        deltas.append((d, header[j], ra, rb))

    # effect favouring the better row
    sign = 1.0 if better == "a" else -1.0
    fav = [(sign * d, h, ra, rb) for d, h, ra, rb in deltas if sign * d > 0]
    fav.sort(key=lambda t: -t[0])
    total = sum(t[0] for t in fav) or 1.0
    chosen = []
    cum = 0.0
    for t in fav:
        chosen.append(t)
        cum += t[0]
        if len(chosen) >= 4 or cum / total >= 0.9:
            break
    if not chosen and deltas:
        deltas.sort(key=lambda t: -abs(t[0]))
        d, h, ra, rb = deltas[0]
        chosen = [(abs(d), h, ra, rb)]

    print(f"Row a: {'actual' if y[a] is not None else 'predicted'} bill = {va:.4f}")
    print(f"Row b: {'actual' if y[b] is not None else 'predicted'} bill = {vb:.4f}")
    print(f"Launch row {better}: it has the lower expected training bill.")
    print("Settings that drive the difference:")
    for s, h, ra, rb in chosen:
        print(f"  {h}: a={ra}, b={rb} (model-estimated saving ~{s:.4f})")
    reasons = [{"column": h, "a": ra, "b": rb} for s, h, ra, rb in chosen]
    return better, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = analyse(path, a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
