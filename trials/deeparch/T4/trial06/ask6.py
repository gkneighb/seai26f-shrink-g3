import json
import sys

import numpy as np

from ask1 import load, to_float
from ask2 import fill


def run(path, a, b):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != gi and j not in ignore]
    nf = len(feat)

    def getx(i):
        r = rows[i]
        return [to_float(r[j]) if j < len(r) else None for j in feat]

    def getg(i):
        r = rows[i]
        return to_float(r[gi]) if gi < len(r) else None

    X, y = [], []
    for i in range(len(rows)):
        if i in (a, b):
            continue
        g = getg(i)
        if g is None:
            continue
        X.append(getx(i))
        y.append(g)
    med = []
    for j in range(nf):
        col = [r[j] for r in X if r[j] is not None]
        med.append(float(np.median(col)) if col else 0.0)

    xa = fill([getx(a)], med)[0]
    xb = fill([getx(b)], med)[0]

    if len(y) >= 5:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=300, random_state=0,
                                      min_samples_leaf=1, n_jobs=1)
        model.fit(fill(X, med), np.array(y, dtype=float))
        f = lambda v: float(model.predict(np.array([v]))[0])
    else:
        m = float(np.mean(y)) if y else 0.0
        f = lambda v: m

    pa, pb = f(xa), f(xb)
    ga, gb = getg(a), getg(b)
    ea = ga if ga is not None else pa
    eb = gb if gb is not None else pb
    better = "a" if ea <= eb else "b"

    # attribution: effect_j = how much row a's value in column j raises the bill vs b's
    effects = []
    for k, j in enumerate(feat):
        ra = rows[a][j] if j < len(rows[a]) else ""
        rb = rows[b][j] if j < len(rows[b]) else ""
        if ra.strip() == rb.strip():
            continue
        va = xa.copy()
        va[k] = xb[k]
        vb = xb.copy()
        vb[k] = xa[k]
        eff = 0.5 * ((pa - f(va)) + (f(vb) - pb))
        effects.append((eff, j, ra, rb))

    # a helps if effect negative (a's value lowers bill); for better == "b", positive
    sign = 1.0 if better == "b" else -1.0
    fav = [(sign * e, j, ra, rb) for e, j, ra, rb in effects if sign * e > 0]
    fav.sort(key=lambda t: -t[0])
    total = sum(t[0] for t in fav) or 1.0
    chosen = []
    acc = 0.0
    for e, j, ra, rb in fav:
        if len(chosen) >= 4 or (acc / total >= 0.85 and chosen):
            break
        chosen.append((e, j, ra, rb))
        acc += e

    name = {"a": a, "b": b}
    print(f"Row a = {a}, row b = {b}.")
    print(f"Bill: row a {'actual ' + format(ga, '.4g') if ga is not None else 'unknown'}"
          f" (model estimate {pa:.4g}); row b "
          f"{'actual ' + format(gb, '.4g') if gb is not None else 'unknown'}"
          f" (model estimate {pb:.4g}).")
    print(f"Launch row {name[better]} (option {better}): lower expected training bill "
          f"({min(ea, eb):.4g} vs {max(ea, eb):.4g}).")
    print("Settings that explain the difference (estimated by swapping each setting "
          "in a random forest trained on the other runs):")
    reasons = []
    for e, j, ra, rb in chosen:
        print(f"  {header[j]}: a={ra}, b={rb} (accounts for about {e:.3g} of bill)")
        reasons.append({"column": header[j], "a": ra, "b": rb})
    if not reasons:
        print("  No single setting stands out; the difference is spread across several.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
