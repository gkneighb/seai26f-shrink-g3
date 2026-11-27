import csv
import json
import sys


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    low = s.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows_sel:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def gini(pos, n):
    if n == 0:
        return 0.0
    p = pos / n
    return 2 * p * (1 - p)


def best_interval(vals, ys):
    pairs = [(v, y) for v, y in zip(vals, ys) if v is not None]
    n = len(pairs)
    if n < 2:
        return None
    total_pos = sum(y for _, y in pairs)
    base = gini(total_pos, n)
    distinct = sorted(set(v for v, _ in pairs))
    if len(distinct) < 2:
        return None
    if len(distinct) > 30:
        cands = sorted(set(distinct[int(i * (len(distinct) - 1) / 30)] for i in range(31)))
    else:
        cands = distinct
    mn, mx = distinct[0], distinct[-1]
    intervals = []
    for t in cands:
        intervals.append((t, mx))
        intervals.append((mn, t))
        if len(distinct) <= 30:
            intervals.append((t, t))
    best = None
    for lo, hi in intervals:
        if lo == mn and hi == mx:
            continue
        inn = [y for v, y in pairs if lo <= v <= hi]
        k = len(inn)
        if k == 0 or k == n:
            continue
        pos_in = sum(inn)
        pos_out = total_pos - pos_in
        rate_in = pos_in / k
        rate_out = pos_out / (n - k)
        if rate_in <= rate_out:
            continue
        gain = base - (k / n) * gini(pos_in, k) - ((n - k) / n) * gini(pos_out, n - k)
        if best is None or gain > best[0]:
            best = (gain, lo, hi, rate_in, rate_out, k)
    return best


def main():
    path = sys.argv[1]
    sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, data = load(path, sel or None)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    goal_set = set(goals)
    ys = []
    for row in data:
        smelly = 0
        for g in goals:
            v = to_num(row[g]) if g < len(row) else None
            if v is not None and v >= 1:
                smelly = 1
        ys.append(smelly)
    n = len(ys)
    print(f"Rows: {n}, smelly (Is_LM+ or Is_FE+): {sum(ys)} ({(sum(ys)/n if n else 0):.1%})")
    results = []
    for i, h in enumerate(header):
        if i in goal_set or h.endswith("X") or not h[:1].isupper():
            continue
        vals = [to_num(row[i]) if i < len(row) else None for row in data]
        b = best_interval(vals, ys)
        if b:
            results.append((b[0], h, b))
    results.sort(key=lambda x: -x[0])
    print("Metrics most associated with smelly methods:")
    factors = []
    for gain, h, (g, lo, hi, rin, rout, k) in results[:6]:
        print(f"  {h} in [{lo:g}, {hi:g}]: smell rate {rin:.1%} inside ({k} rows) vs {rout:.1%} outside (gain {g:.4f})")
        if lo == hi:
            factors.append({"column": h, "value": lo})
        else:
            factors.append({"column": h, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
