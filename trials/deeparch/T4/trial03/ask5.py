import sys
import json

import numpy as np

from ask1 import load, find_goal, parse
from ask2 import feature_indices, goal_indices, to_float


def num(x):
    return int(x) if float(x).is_integer() else float(x)


def welch(a, b):
    if len(a) < 3 or len(b) < 3:
        return 0.0
    va = a.var(ddof=1) / len(a)
    vb = b.var(ddof=1) / len(b)
    d = np.sqrt(va + vb)
    return (a.mean() - b.mean()) / d if d > 0 else 0.0


def best_for_column(raw, y):
    vals = [to_float(s) for s in raw]
    ok = sum(v is not None for v in vals)
    present = sum(s.strip() not in ("?", "") for s in raw)
    best = None  # (t, spec, n_in)
    if present and ok >= 0.9 * present:
        idx = np.array([i for i, v in enumerate(vals) if v is not None])
        x = np.array([vals[i] for i in idx])
        yy = y[idx]
        uniq = np.unique(x)
        if len(uniq) <= 12:
            groups = [(u, u) for u in uniq]
        else:
            edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
            groups = []
            lo_prev = None
            bins = np.digitize(x, edges[1:-1], right=True)
            for b in np.unique(bins):
                m = x[bins == b]
                groups.append((m.min(), m.max()))
        for i in range(len(groups)):
            for j in range(i, len(groups)):
                lo, hi = groups[i][0], groups[j][1]
                m = (x >= lo) & (x <= hi)
                if m.sum() < 0.08 * len(x) or m.mean() > 0.6:
                    continue
                t = welch(yy[m], yy[~m])
                if best is None or t > best[0]:
                    if lo == hi:
                        spec = {"value": num(lo)}
                    else:
                        spec = {"lo": num(lo), "hi": num(hi)}
                    best = (t, spec, int(m.sum()), float(yy[m].mean()), float(yy[~m].mean()))
    else:
        cats = {}
        for i, s in enumerate(raw):
            s = s.strip()
            if s not in ("?", ""):
                cats.setdefault(s, []).append(i)
        for c, ii in cats.items():
            m = np.zeros(len(raw), bool)
            m[ii] = True
            if m.sum() < 0.05 * len(raw) or m.all():
                continue
            t = welch(y[m], y[~m])
            if best is None or t > best[0]:
                best = (t, {"value": c}, int(m.sum()), float(y[m].mean()), float(y[~m].mean()))
    return best


def analyse(path):
    header, rows = load(path)
    gi = find_goal(header)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    known = parse(rows, gi)
    ids = [i for i, _ in known]
    y = np.array([v for _, v in known])
    found = []
    for c in fidx:
        raw = [rows[i][c] if c < len(rows[i]) else "?" for i in ids]
        b = best_for_column(raw, y)
        if b and b[0] > 3.0:
            found.append((b[0], header[c], b))
    found.sort(key=lambda t: -t[0])
    found = found[:6]
    print(f"Why runs are expensive ({header[gi]}, {len(y)} runs, overall mean {y.mean():.4f}):")
    factors = []
    for t, name, b in found:
        spec = dict(b[1])
        desc = ", ".join(f"{k}={v}" for k, v in spec.items())
        print(f"  {name} [{desc}]: n={b[2]}, mean bill {b[3]:.4f} vs {b[4]:.4f} elsewhere (t={t:.1f})")
        d = {"column": name}
        d.update(spec)
        factors.append(d)
    if not factors:
        print("  No knob clearly drives the bill.")
    return factors


def main():
    factors = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
