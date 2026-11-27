import csv
import sys
import json


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [x for x in r if x]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def best_range(vals, labels):
    """vals: list of floats, labels: 0/1. Return (score, lo, hi, tp, n_in)."""
    P = sum(labels)
    N = len(labels) - P
    if P == 0 or N == 0:
        return None
    uniq = sorted(set(vals))
    if len(uniq) < 2:
        return None
    pos = {}
    neg = {}
    for v, l in zip(vals, labels):
        d = pos if l else neg
        d[v] = d.get(v, 0) + 1
    if len(uniq) > 30:
        cand = sorted({uniq[int(i * (len(uniq) - 1) / 29)] for i in range(30)})
    else:
        cand = uniq
    # cumulative counts at each unique value
    cp, cn = {}, {}
    a = b = 0
    for u in uniq:
        a += pos.get(u, 0)
        b += neg.get(u, 0)
        cp[u], cn[u] = a, b
    idx = {u: i for i, u in enumerate(uniq)}

    def before(u):
        i = idx[u]
        if i == 0:
            return 0, 0
        return cp[uniq[i - 1]], cn[uniq[i - 1]]

    best = None
    for i, lo in enumerate(cand):
        bp, bn = before(lo)
        for hi in cand[i:]:
            tp = cp[hi] - bp
            fp = cn[hi] - bn
            if tp + fp == 0:
                continue
            score = tp / P - fp / N
            if best is None or score > best[0]:
                best = (score, lo, hi, tp, tp + fp)
    return best


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    gi = [i for i in goals if header[i].endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]

    labels = []
    for r in data:
        s = 0
        for g in gi:
            v = num(r[g]) if g < len(r) else None
            if v is not None and v > 0:
                s = 1
        labels.append(s)
    P = sum(labels)
    print(f"{len(data)} methods, {P} smelly ({100.0 * P / max(1, len(data)):.1f}%) "
          f"by {', '.join(header[g] for g in gi)}")

    results = []
    for c in feats:
        vals, labs = [], []
        for r, l in zip(data, labels):
            v = num(r[c]) if c < len(r) else None
            if v is None:
                continue
            vals.append(v)
            labs.append(l)
        b = best_range(vals, labs)
        if b and b[0] > 0:
            results.append((b[0], c, b))
    results.sort(key=lambda t: -t[0])

    print("\nMetrics that best separate smelly from clean methods:")
    factors = []
    for score, c, (sc, lo, hi, tp, nin) in results[:6]:
        prec = tp / nin
        print(f"  {header[c]} in [{lo:g}, {hi:g}]: covers {tp}/{P} smelly, "
              f"precision {prec:.2f}, separation {sc:.2f}")
        if lo == hi:
            factors.append({"column": header[c], "value": lo})
        else:
            factors.append({"column": header[c], "lo": lo, "hi": hi})
    if not results:
        print("  no discriminating metric found")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
