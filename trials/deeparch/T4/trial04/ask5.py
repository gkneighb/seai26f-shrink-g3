import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, is_missing, GOAL


def candidates(vals, nums):
    """Yield (descriptor, boolean mask) groups for one column."""
    n = len(vals)
    present = np.array([v is not None for v in vals])
    uniq = sorted(set(v for v in vals if v is not None))
    out = []
    if nums is not None and len(uniq) > 8:
        arr = np.array([nums[i] if present[i] else np.nan for i in range(n)])
        qs = np.unique(np.nanquantile(arr, [0.0, 0.25, 0.5, 0.75, 1.0]))
        bins = []
        for k in range(len(qs) - 1):
            lo, hi = qs[k], qs[k + 1]
            if k == len(qs) - 2:
                m = (arr >= lo) & (arr <= hi)
            else:
                m = (arr >= lo) & (arr < hi)
            bins.append(m)
        for w in (1, 2):
            for k in range(len(bins) - w + 1):
                m = np.zeros(n, bool)
                for b in bins[k:k + w]:
                    m |= b
                if m.sum() == 0 or m.sum() == present.sum():
                    continue
                sel = arr[m]
                out.append(({"lo": float(sel.min()), "hi": float(sel.max())}, m))
    else:
        for u in uniq:
            m = np.array([v == u for v in vals])
            if m.sum() == present.sum():
                continue
            out.append(({"value": u}, m))
    return out


def analyse(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    s = set(subset) if subset else None
    idx = []
    ys = []
    for i, r in enumerate(rows):
        if not r or all(c.strip() == "" for c in r):
            continue
        if s is not None and i not in s:
            continue
        y = goal_value(r, gi)
        if y is None:
            continue
        idx.append(i)
        ys.append(y)
    ys = np.array(ys)
    if len(ys) < 8:
        print("Not enough rows with a bill.")
        return []
    thr = np.quantile(ys, 0.75)
    exp = ys >= thr
    p0 = exp.mean()
    print(f"{len(ys)} runs; 'expensive' = bill >= {thr:.4g} (top quarter).")

    results = []
    for j, h in enumerate(header):
        if j == gi or h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        vals = []
        nums = []
        allnum = True
        for i in idx:
            r = rows[i]
            v = r[j].strip() if j < len(r) else "?"
            if is_missing(v):
                vals.append(None)
                nums.append(np.nan)
                continue
            vals.append(v)
            try:
                nums.append(float(v))
            except ValueError:
                allnum = False
                nums.append(np.nan)
        best = None
        for desc, m in candidates(vals, nums if allnum else None):
            k = int(m.sum())
            if k < 5:
                continue
            p = exp[m].mean()
            z = (p - p0) / np.sqrt(p0 * (1 - p0) / k)
            if best is None or z > best[0]:
                best = (z, desc, k, p, float(np.median(ys[m])))
        if best and best[0] > 2.5:
            results.append((best[0], h, best))
    results.sort(key=lambda t: -t[0])
    factors = []
    med_all = float(np.median(ys))
    print(f"Overall median bill {med_all:.4g}. Settings most over-represented among expensive runs:")
    for z, h, (zz, desc, k, p, med) in results[:6]:
        f = {"column": h}
        f.update(desc)
        factors.append(f)
        what = desc["value"] if "value" in desc else f"{desc['lo']:.4g} to {desc['hi']:.4g}"
        print(f"  {h} = {what}: {k} runs, {p*100:.0f}% of them expensive "
              f"(vs {p0*100:.0f}% overall), median bill {med:.4g}, score {zz:.1f}")
    if not factors:
        print("  No single knob stands out clearly.")
    return factors


def main(path, subset=None):
    factors = analyse(path, subset)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
