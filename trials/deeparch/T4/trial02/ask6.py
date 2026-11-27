import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, GOAL, is_ignored
from ask4 import parse, impute


def analyse(header, rows, a, b):
    goal = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != goal and not is_ignored(h)]
    X, y = parse(header, rows)
    train = [i for i in range(len(rows)) if i not in (a, b) and y[i] is not None]
    if len(train) >= 3:
        Xt = X[train]
        med = np.nanmedian(Xt, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
        model.fit(impute(Xt, med), np.array([y[k] for k in train]))
        xa = impute(X[a:a + 1], med)[0]
        xb = impute(X[b:b + 1], med)[0]
        pa, pb = model.predict(np.vstack([xa, xb]))
    else:
        model = None
        vals = [v for v in y if v is not None]
        pa = pb = float(np.mean(vals)) if vals else 0.0
        xa = xb = None
    # use actual bills when both known
    if y[a] is not None and y[b] is not None:
        sa, sb = y[a], y[b]
        basis = "recorded bills"
    else:
        sa, sb = float(pa), float(pb)
        basis = "model-estimated bills"
    better = "a" if sa <= sb else "b"
    if better == "a":
        good, bad, xg, xw = a, b, xa, xb
    else:
        good, bad, xg, xw = b, a, xb, xa
    cands = []
    for k, j in enumerate(feat):
        rg = rows[good][j] if j < len(rows[good]) else "?"
        rw = rows[bad][j] if j < len(rows[bad]) else "?"
        if rg == rw:
            continue
        drop = 0.0
        if model is not None:
            v = xw.copy()
            v[k] = xg[k]
            drop = float(pb_pred(model, xw) - pb_pred(model, v))
        cands.append((drop, j))
    cands.sort(key=lambda t: -t[0])
    chosen = [c for c in cands if c[0] > 0][:3]
    if not chosen:
        chosen = cands[:2]
    reasons = []
    for drop, j in chosen:
        ra = rows[a][j] if j < len(rows[a]) else "?"
        rb = rows[b][j] if j < len(rows[b]) else "?"
        reasons.append({"column": header[j], "a": ra, "b": rb, "_drop": drop})
    return better, sa, sb, basis, reasons


def pb_pred(model, v):
    return float(model.predict(v.reshape(1, -1))[0])


def main():
    header, rows = load(sys.argv[1])
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    better, sa, sb, basis, reasons = analyse(header, rows, a, b)
    name = {"a": a, "b": b}
    print("Comparing row %d (a) with row %d (b), using %s:" % (a, b, basis))
    print("row %d: bill %.4f; row %d: bill %.4f" % (a, sa, b, sb))
    print("Launch row %d (%s): lower expected training bill (%.4f vs %.4f)."
          % (name[better], better, min(sa, sb), max(sa, sb)))
    if reasons:
        print("Knob settings that explain the difference:")
    for r in reasons:
        print("%s: row %d = %s, row %d = %s (model-estimated saving %.4f)"
              % (r["column"], a, r["a"], b, r["b"], r["_drop"]))
    out = [{"column": r["column"], "a": r["a"], "b": r["b"]} for r in reasons]
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
