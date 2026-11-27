import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    feats = [i for i, h in enumerate(header)
             if i != gi and not h.endswith("X")]

    X = np.array([[to_num(r[i]) for i in feats] for r in rows], float)
    y = np.array([to_num(r[gi]) for r in rows], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    ok = ~np.isnan(y)
    model = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=2)
    model.fit(X[ok], y[ok])

    xa, xb = X[ia].copy(), X[ib].copy()
    pa, pb = model.predict([xa, xb])
    ya, yb = y[ia], y[ib]
    ca = ya if not math.isnan(ya) else pa
    cb = yb if not math.isnan(yb) else pb
    better = "a" if ca <= cb else "b"

    # effect of each feature on cost going from a to b (positive = b costlier)
    effects = []
    for k, fi in enumerate(feats):
        if xa[k] == xb[k]:
            continue
        a2 = xa.copy(); a2[k] = xb[k]
        b2 = xb.copy(); b2[k] = xa[k]
        pa2, pb2 = model.predict([a2, b2])
        e = 0.5 * ((pa2 - pa) + (pb - pb2))
        effects.append((e, fi))

    sign = 1.0 if cb > ca else -1.0  # direction in which b is costlier
    aligned = sorted([t for t in effects if t[0] * sign > 0],
                     key=lambda t: -abs(t[0]))
    chosen = aligned[:3]
    if not chosen:
        chosen = sorted(effects, key=lambda t: -abs(t[0]))[:3]

    print(f"Row a (#{ia}) bill: {rows[ia][gi]}; row b (#{ib}) bill: {rows[ib][gi]}")
    winner = ia if better == "a" else ib
    print(f"Launch row {better} (#{winner}): it has the lower expected training bill.")
    print("Main settings driving the difference (model-estimated effect on bill, a -> b):")
    reasons = []
    for e, fi in chosen:
        name = header[fi]
        print(f"  {name}: a={rows[ia][fi]}, b={rows[ib][fi]} (effect {e:+.4g})")
        reasons.append({"column": name, "a": rows[ia][fi], "b": rows[ib][fi]})

    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
