import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def best_interval(x, y):
    # x: values (nan allowed), y: bool smelly. Returns (score, lo, hi, prec, rec)
    ok = ~np.isnan(x)
    x = x[ok]; y = y[ok]
    if len(x) == 0 or y.sum() == 0:
        return None
    u = np.unique(x)
    if len(u) < 2:
        return None
    if len(u) > 30:
        cands = np.unique(np.quantile(x, np.linspace(0, 1, 31)))
    else:
        cands = u
    P = y.sum()
    best = None
    for i, lo in enumerate(cands):
        for hi in cands[i:]:
            m = (x >= lo) & (x <= hi)
            n = m.sum()
            if n == 0:
                continue
            tp = (m & y).sum()
            prec = tp / n
            rec = tp / P
            if prec + rec == 0:
                continue
            f1 = 2 * prec * rec / (prec + rec)
            if prec <= P / len(y):
                continue
            if best is None or f1 > best[0]:
                best = (f1, lo, hi, prec, rec)
    return best


def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]

    def val(s):
        try:
            return float(s)
        except ValueError:
            return float("nan")

    data = np.array([[val(r[i]) if i < len(r) else float("nan") for i in range(len(header))]
                     for r in rows])
    y = np.zeros(len(rows), bool)
    for g in goals:
        y |= np.nan_to_num(data[:, g]) == 1
    print(f"Rows: {len(rows)}, smelly (any of {[header[g] for g in goals]}): {int(y.sum())} "
          f"({100*y.mean():.1f}%)")
    for g in goals:
        print(f"  {header[g]}: {int((np.nan_to_num(data[:, g]) == 1).sum())}")

    res = []
    for i in feats:
        b = best_interval(data[:, i], y)
        if b:
            res.append((b, header[i]))
    res.sort(key=lambda t: -t[0][0])
    print("\nMetrics that best separate smelly methods (interval, precision, recall):")
    factors = []
    for b, name in res[:6]:
        f1, lo, hi, p, r = b
        print(f"  {name}: {lo:g}..{hi:g}  precision={p:.2f} recall={r:.2f} F1={f1:.2f}")
        if lo == hi:
            factors.append({"column": name, "value": lo if lo != int(lo) else int(lo)})
        else:
            fl = lambda v: int(v) if v == int(v) else float(v)
            factors.append({"column": name, "lo": fl(lo), "hi": fl(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
