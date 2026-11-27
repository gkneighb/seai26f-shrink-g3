import sys
import json

import numpy as np

from ask1 import load
from ask2 import parse_float

GOAL = "Aws-theano-"


def score(yin, yout, std):
    if len(yin) < 3 or len(yout) < 3 or std == 0:
        return -1e9
    d = yin.mean() - yout.mean()
    se = std * np.sqrt(1.0 / len(yin) + 1.0 / len(yout))
    return d / se


def best_for_column(vals, y, std):
    mask = ~np.isnan(vals)
    v = vals[mask]
    yy = y[mask]
    if len(v) < 6:
        return None
    uniq = np.unique(v)
    best = None
    if len(uniq) <= 8:
        for u in uniq:
            m = v == u
            s = score(yy[m], yy[~m], std)
            if best is None or s > best[0]:
                best = (s, {"value": float(u)}, yy[m].mean(), int(m.sum()))
        if best:
            val = best[1]["value"]
            if val == int(val):
                best[1]["value"] = int(val)
    else:
        qs = np.unique(np.quantile(v, np.linspace(0, 1, 9)))
        edges = list(qs)
        nb = len(edges) - 1
        for i in range(nb):
            for j in range(i, nb):
                lo, hi = edges[i], edges[j + 1]
                m = (v >= lo) & (v <= hi)
                if m.all():
                    continue
                s = score(yy[m], yy[~m], std)
                if best is None or s > best[0]:
                    lo_a = float(v[m].min())
                    hi_a = float(v[m].max())
                    best = (s, {"lo": lo_a, "hi": hi_a}, yy[m].mean(), int(m.sum()))
    return best


def analyze(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat = [j for j, h in enumerate(header)
            if j != gi and not h.endswith("X")]
    ys, idx = [], []
    for i, r in enumerate(rows):
        y = parse_float(r[gi]) if gi < len(r) else None
        if y is not None:
            ys.append(y)
            idx.append(i)
    y = np.array(ys)
    if len(y) < 8:
        return [], header
    std = y.std()
    cands = []
    for j in feat:
        vals = np.array([
            (parse_float(rows[i][j]) if j < len(rows[i]) else None)
            if True else None for i in idx
        ], dtype=object)
        vals = np.array([np.nan if x is None else x for x in vals], dtype=float)
        b = best_for_column(vals, y, std)
        if b and b[0] > 2.0 and b[2] > y.mean():
            d = {"column": header[j]}
            d.update(b[1])
            cands.append((b[0], d, b[2], b[3]))
    cands.sort(key=lambda t: -t[0])
    return cands[:6], header


def main():
    path = sys.argv[1]
    cands, header = analyze(path)
    print("Knobs most associated with expensive runs (higher Aws-theano- bill):")
    out = []
    for s, d, m, n in cands:
        if "value" in d:
            desc = f"{d['column']} = {d['value']}"
        else:
            desc = f"{d['column']} in [{d['lo']}, {d['hi']}]"
        print(f"  {desc}: mean bill {m:.4f} over {n} runs (strength {s:.1f})")
        out.append(d)
    if not out:
        print("  No clear knob stands out.")
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
