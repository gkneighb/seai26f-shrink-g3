import csv
import json
import sys


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def best_interval(vals, ys, base):
    pts = [(v, y) for v, y in zip(vals, ys) if v is not None]
    if not pts:
        return None
    distinct = sorted(set(v for v, _ in pts))
    if len(distinct) < 2:
        return None
    if len(distinct) > 30:
        step = (len(distinct) - 1) / 29.0
        cands = sorted(set(distinct[int(round(i * step))] for i in range(30)))
    else:
        cands = distinct
    mn, mx = distinct[0], distinct[-1]
    total_pos = sum(y for _, y in pts)
    if total_pos == 0:
        return None
    intervals = []
    for t in cands:
        intervals.append((t, mx))
        intervals.append((mn, t))
        if len(distinct) <= 10:
            intervals.append((t, t))
    best = None
    for lo, hi in intervals:
        if lo == mn and hi == mx:
            continue
        n = p = 0
        for v, y in pts:
            if lo <= v <= hi:
                n += 1
                p += y
        if n == 0 or p == 0:
            continue
        prec = p / n
        rec = p / total_pos
        if prec <= base:
            continue
        f1 = 2 * prec * rec / (prec + rec)
        if best is None or f1 > best[0]:
            best = (f1, lo, hi, prec, rec, n)
    return best


def fmt(x):
    return int(x) if float(x).is_integer() else x


def analyze(path, picks):
    header, rows = load(path)
    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    ys = []
    keep = []
    for k, row in enumerate(rows):
        gs = [num(row[i]) for i in gi]
        if any(g is None for g in gs):
            continue
        keep.append(k)
        ys.append(1 if any(g == 1 for g in gs) else 0)
    base = sum(ys) / max(1, len(ys))
    print(f"Rows: {len(ys)}, smelly (Is_LM+ or Is_FE+): {sum(ys)} ({base:.1%})")
    res = []
    for i, h in enumerate(header):
        if i in gi or h.endswith("X") or not h[:1].isupper():
            continue
        vals = [num(rows[k][i]) if i < len(rows[k]) else None for k in keep]
        b = best_interval(vals, ys, base)
        if b:
            res.append((b, h))
    res.sort(key=lambda x: -x[0][0])
    print("Metrics most associated with smelly methods (interval, precision, recall):")
    factors = []
    for (f1, lo, hi, prec, rec, n), h in res[:6]:
        print(f"  {h}: {fmt(lo)}..{fmt(hi)}  precision={prec:.2f} recall={rec:.2f} "
              f"(n={n}, F1={f1:.2f})")
        if lo == hi:
            factors.append({"column": h, "value": fmt(lo)})
        else:
            factors.append({"column": h, "lo": fmt(lo), "hi": fmt(hi)})
    for p in picks:
        if 0 <= p < len(rows):
            print(f"Row {p}: {dict(zip(header, rows[p]))}")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    picks = []
    for a in sys.argv[2:]:
        try:
            picks.append(int(a))
        except ValueError:
            pass
    analyze(sys.argv[1], picks)


if __name__ == "__main__":
    main()
