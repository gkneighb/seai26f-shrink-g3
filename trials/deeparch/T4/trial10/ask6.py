import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build_features, to_float, GOAL


def same(u, v):
    fu, fv = to_float(u), to_float(v)
    if fu is not None and fv is not None:
        return fu == fv
    return u.strip() == v.strip()


def compare_rows(header, rows, a, b):
    g = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != g and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    y = [to_float(r[g]) if len(r) > g else None for r in rows]
    train = [i for i, v in enumerate(y) if v is not None and i not in (a, b)]
    if not train:
        train = [i for i, v in enumerate(y) if v is not None]
    model = None
    if train:
        model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        model.fit(X[train], np.array([y[i] for i in train]))

    def pred(M):
        return model.predict(M) if model is not None else np.zeros(len(M))

    pa, pb = (float(p) for p in pred(X[[a, b]]))
    ba = y[a] if y[a] is not None else pa
    bb = y[b] if y[b] is not None else pb
    better = "a" if ba <= bb else "b"
    bi, wi = (a, b) if better == "a" else (b, a)

    def cell(i, j):
        return rows[i][j] if j < len(rows[i]) else "?"

    base = float(pred(X[[wi]])[0])
    cands = []
    for k, j in enumerate(feat_idx):
        if same(cell(a, j), cell(b, j)):
            continue
        Xw = X[wi].copy()
        Xw[k] = X[bi][k]
        gain = base - float(pred(Xw.reshape(1, -1))[0])
        cands.append((gain, j))
    cands.sort(key=lambda t: -t[0])
    chosen = [c for c in cands if c[0] > 0][:5]
    if not chosen and cands:
        chosen = cands[:1]
    reasons = [{"column": header[j], "a": cell(a, j), "b": cell(b, j)}
               for _, j in chosen]
    return better, ba, bb, pa, pb, y[a] is not None, y[b] is not None, chosen, reasons


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, ba, bb, pa, pb, ka, kb, chosen, reasons = compare_rows(header, rows, a, b)
    print(f"Row a ({a}): {'recorded' if ka else 'estimated'} bill {ba:.4f} "
          f"(model estimate {pa:.4f})")
    print(f"Row b ({b}): {'recorded' if kb else 'estimated'} bill {bb:.4f} "
          f"(model estimate {pb:.4f})")
    name = a if better == "a" else b
    print(f"Launch row {name} ({better}): it has the lower expected bill.")
    print("Settings that explain the difference (estimated saving in bill from the better row's value):")
    for (gain, _), r in zip(chosen, reasons):
        print(f"  {r['column']}: a={r['a']} b={r['b']} (model effect {gain:.4f})")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
