import csv
import sys
import json


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows_sel:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def gini(p):
    return 2 * p * (1 - p)


def analyse(header, data):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h[:1].isupper() and not h.endswith("X")]
    y = []
    for row in data:
        y.append(any(row[g].strip() == "1" for g in goals))
    n = len(y)
    pos = sum(y)
    print(f"Rows: {n}; smelly (Is_LM+ or Is_FE+): {pos}")
    for g in goals:
        c = sum(1 for row in data if row[g].strip() == "1")
        print(f"  {header[g]}: {c}")
    if n == 0 or pos == 0 or pos == n:
        return []
    base = pos / n
    g0 = gini(base)
    results = []
    for c in feats:
        pts = []
        for row, yy in zip(data, y):
            try:
                v = float(row[c])
            except (ValueError, IndexError):
                continue
            pts.append((v, yy))
        if len(pts) < 2:
            continue
        vals = sorted(set(v for v, _ in pts))
        if len(vals) < 2:
            continue
        if len(vals) > 60:
            step = len(vals) / 60
            cands = sorted(set(vals[int(i * step)] for i in range(60)))
        else:
            cands = vals
        m = len(pts)
        best = None
        for t in cands:
            for side in ("le", "ge"):
                if side == "le":
                    ins = [(v, yy) for v, yy in pts if v <= t]
                    out = [(v, yy) for v, yy in pts if v > t]
                else:
                    ins = [(v, yy) for v, yy in pts if v >= t]
                    out = [(v, yy) for v, yy in pts if v < t]
                if not ins or not out:
                    continue
                pi = sum(yy for _, yy in ins) / len(ins)
                po = sum(yy for _, yy in out) / len(out)
                if pi <= po:
                    continue
                gain = g0 - (len(ins) * gini(pi) + len(out) * gini(po)) / m
                if best is None or gain > best[0]:
                    lo = min(v for v, _ in ins)
                    hi = max(v for v, _ in ins)
                    best = (gain, lo, hi, pi, len(ins))
        if best:
            results.append((best[0], header[c], best[1], best[2], best[3], best[4]))
    results.sort(reverse=True)
    return results, base


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [rows]")
        return
    sel = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(sys.argv[1], sel)
    out = analyse(header, data)
    factors = []
    if out:
        results, base = out
        print(f"Base smelly rate: {base:.3f}")
        print("Metrics most separating smelly methods:")
        for gain, name, lo, hi, p, cnt in results[:6]:
            print(f"  {name} in [{lo:g}, {hi:g}]: smelly rate {p:.2f} "
                  f"({cnt} methods), gain {gain:.4f}")
            if lo == hi:
                factors.append({"column": name, "value": lo})
            else:
                factors.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
