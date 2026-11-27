import sys
import json
import csv
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except Exception:
        return None


def analyze(path, subset=None):
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    feats = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    data = []
    for k, row in enumerate(rows):
        y = to_float(row[gi])
        if y is None:
            continue
        data.append((k, row, y))
    ys = np.array([d[2] for d in data])
    n = len(ys)
    print(f"Rows with a bill: {n}; bill min {ys.min():.4g}, median {np.median(ys):.4g}, max {ys.max():.4g}")
    thr = np.quantile(ys, 0.75)
    exp = ys >= thr
    print(f"Expensive = top quartile (bill >= {thr:.4g})")
    cands = []
    for i in feats:
        name = header[i]
        vals = [to_float(d[1][i]) if i < len(d[1]) else None for d in data]
        if any(v is None for v in vals):
            continue
        v = np.array(vals)
        uniq = np.unique(v)
        if len(uniq) < 2:
            continue
        corr = np.corrcoef(v, ys)[0, 1]
        print(f"{name}: correlation with bill {corr:+.2f}")
        if len(uniq) <= 8:
            for u in uniq:
                m = v == u
                if m.sum() >= 3:
                    lift = exp[m].mean() - exp.mean()
                    cands.append((abs(lift) * np.sqrt(m.sum()), name, ("value", u), exp[m].mean(), m.sum(), lift))
        # range: top-quartile of feature values / bottom
        qs = np.quantile(v, [0, 0.25, 0.5, 0.75, 1])
        for a, b in zip(qs[:-1], qs[1:]):
            pass
        for lo_q, hi_q in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
            lo = np.quantile(v, lo_q)
            hi = np.quantile(v, hi_q)
            m = (v >= lo) & (v <= hi)
            if m.sum() >= 5 and len(uniq) > 8:
                lift = exp[m].mean() - exp.mean()
                cands.append((abs(lift) * np.sqrt(m.sum()), name, ("range", lo, hi), exp[m].mean(), m.sum(), lift))
    cands.sort(key=lambda c: -c[0])
    factors = []
    used = {}
    for sc, name, spec, rate, cnt, lift in cands:
        if lift <= 0:
            continue
        if used.get(name, 0) >= 1:
            continue
        used[name] = 1
        if spec[0] == "value":
            f = {"column": name, "value": spec[1]}
            desc = f"{name} = {spec[1]}"
        else:
            f = {"column": name, "lo": float(spec[1]), "hi": float(spec[2])}
            desc = f"{name} in [{spec[1]:.4g}, {spec[2]:.4g}]"
        print(f"Expensive factor: {desc}: {rate:.0%} of those runs are expensive vs {exp.mean():.0%} overall ({cnt} runs)")
        factors.append(f)
        if len(factors) >= 6:
            break
    return factors


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv")
        return
    factors = analyze(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
