import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL, build


def fit_model(header, rows):
    gi, feat_idx = build(header, rows)
    X, y = [], []
    for r in rows:
        if len(r) <= gi:
            continue
        v = to_float(r[gi])
        if v is None:
            continue
        X.append([np.nan if (to_float(r[k]) is None if k < len(r) else True)
                  else to_float(r[k]) for k in feat_idx])
        y.append(v)
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    if len(y) == 0:
        return gi, feat_idx, None, None
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=300, random_state=0)
    m.fit(X, y)
    return gi, feat_idx, m, med


def vec(row, feat_idx, med):
    out = []
    for j, k in enumerate(feat_idx):
        v = to_float(row[k]) if k < len(row) else None
        out.append(med[j] if v is None else v)
    return np.array(out, dtype=float)


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    gi, feat_idx, model, med = fit_model(header, rows)
    ra, rb = rows[a], rows[b]
    ya = to_float(ra[gi]) if gi < len(ra) else None
    yb = to_float(rb[gi]) if gi < len(rb) else None
    va = vec(ra, feat_idx, med)
    vb = vec(rb, feat_idx, med)
    pa = float(model.predict(va.reshape(1, -1))[0])
    pb = float(model.predict(vb.reshape(1, -1))[0])
    ea = ya if ya is not None else pa
    eb = yb if yb is not None else pb
    src_a = "actual" if ya is not None else "predicted"
    src_b = "actual" if yb is not None else "predicted"
    better = "a" if ea <= eb else "b"
    print(f"Row {a}: {src_a} bill {ea:.4g} (model estimate {pa:.4g})")
    print(f"Row {b}: {src_b} bill {eb:.4g} (model estimate {pb:.4g})")

    if better == "a":
        vg, vw = va, vb
    else:
        vg, vw = vb, va
    base_g = float(model.predict(vg.reshape(1, -1))[0])
    base_w = float(model.predict(vw.reshape(1, -1))[0])
    effects = []
    for j, k in enumerate(feat_idx):
        sa = ra[k].strip() if k < len(ra) else ""
        sb = rb[k].strip() if k < len(rb) else ""
        if sa == sb:
            continue
        w2 = vw.copy()
        w2[j] = vg[j]
        g2 = vg.copy()
        g2[j] = vw[j]
        e1 = base_w - float(model.predict(w2.reshape(1, -1))[0])
        e2 = float(model.predict(g2.reshape(1, -1))[0]) - base_g
        effects.append(((e1 + e2) / 2, k))
    effects.sort(key=lambda t: -t[0])
    chosen = [t for t in effects if t[0] > 0][:3]
    if not chosen:
        chosen = effects[:3]
    reasons = []
    cheaper = "a" if better == "a" else "b"
    print(f"Launch row {a if better == 'a' else b} (option {cheaper}); it is the cheaper config "
          f"({min(ea, eb):.4g} vs {max(ea, eb):.4g}, {max(ea, eb) / max(min(ea, eb), 1e-300):.2f}x).")
    print("Main knob differences driving the gap:")
    for eff, k in chosen:
        sa = ra[k].strip() if k < len(ra) else ""
        sb = rb[k].strip() if k < len(rb) else ""
        reasons.append({"column": header[k], "a": sa, "b": sb})
        print(f"- {header[k]}: a={sa}, b={sb} (model-estimated effect {eff:.3g} on bill)")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
