import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        v = float(s)
        return int(v) if v == int(v) and "." not in s and "e" not in s.lower() else v
    except Exception:
        return None


def analyse(header, rows):
    goal = "Aws-theano-"
    gi = header.index(goal)
    y, keep = [], []
    for i, r in enumerate(rows):
        v = num(r[gi].strip()) if gi < len(r) else None
        if v is not None:
            y.append(float(v))
            keep.append(i)
    y = np.array(y)
    thr = np.quantile(y, 0.75)
    exp = y >= thr
    base = exp.mean()
    print(f"Rows: {len(y)}; cost min {y.min():.4g}, median {np.median(y):.4g}, max {y.max():.4g}")
    print(f"'Expensive' = top quartile (cost >= {thr:.4g}); base rate {base:.2f}")
    cands = []
    for ci, name in enumerate(header):
        if ci == gi or name.endswith("X"):
            continue
        raw = [rows[i][ci].strip() if ci < len(rows[i]) else "?" for i in keep]
        vals = [num(s) if s != "?" else None for s in raw]
        if any(v is None for v in vals):
            continue
        arr = np.array(vals, dtype=float)
        uniq = sorted(set(vals))
        opts = []
        if len(uniq) <= 8:
            for u in uniq:
                opts.append((arr == float(u), {"column": name, "value": u}))
        else:
            qs = np.quantile(arr, [0, 0.25, 0.5, 0.75, 1.0])
            for k in range(4):
                lo, hi = qs[k], qs[k + 1]
                m = (arr >= lo) & ((arr <= hi) if k == 3 else (arr < hi))
                if m.sum() == 0:
                    continue
                opts.append((m, {"column": name, "lo": float(arr[m].min()), "hi": float(arr[m].max())}))
        for m, d in opts:
            n = m.sum()
            if n < 5:
                continue
            frac = exp[m].mean()
            score = (frac - base) * np.sqrt(n)
            cands.append((score, frac, n, y[m].mean(), d))
    cands.sort(key=lambda t: -t[0])
    chosen, used = [], set()
    for sc, frac, n, mean, d in cands:
        if sc <= 0 or d["column"] in used:
            continue
        used.add(d["column"])
        chosen.append((sc, frac, n, mean, d))
        if len(chosen) == 6:
            break
    print("Settings most associated with expensive runs:")
    for sc, frac, n, mean, d in chosen:
        desc = f"{d['column']} = {d['value']}" if "value" in d else f"{d['column']} in [{d['lo']:.4g}, {d['hi']:.4g}]"
        print(f"  {desc}: {n} runs, {frac:.0%} expensive, mean cost {mean:.4g}")
    return [c[4] for c in chosen]


def main():
    header, rows = load(sys.argv[1])
    factors = analyse(header, rows)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
