import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def gini(p, n):
    return 0.0 if n == 0 else 2 * p / n * (1 - p / n) * n


def best_split(vals, y):
    pairs = [(v, t) for v, t in zip(vals, y) if v is not None]
    n = len(pairs)
    if n < 2:
        return None
    pairs.sort()
    uniq = sorted(set(v for v, _ in pairs))
    if len(uniq) < 2:
        return None
    if len(uniq) > 60:
        step = len(uniq) / 60.0
        cands = [uniq[int(i * step)] for i in range(60)]
    else:
        cands = uniq[:-1]
    P = sum(t for _, t in pairs)
    base = gini(P, n)
    best = None
    for c in cands:
        left = [(v, t) for v, t in pairs if v <= c]
        right = [(v, t) for v, t in pairs if v > c]
        if not left or not right:
            continue
        lp = sum(t for _, t in left)
        rp = P - lp
        gain = base - gini(lp, len(left)) - gini(rp, len(right))
        if best is None or gain > best[0]:
            lr = lp / len(left)
            rr = rp / len(right)
            side = left if lr >= rr else right
            best = (gain / n, side[0][0], side[-1][0], max(lr, rr), min(lr, rr), len(side))
    return best


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    y = []
    for r in rows:
        y.append(1 if any(num(r[idx[g]]) == 1 for g in goals) else 0)
    total = len(y)
    print(f"{total} methods, {sum(y)} smelly (Is_LM+ or Is_FE+), base rate {sum(y)/max(total,1):.2%}")
    for g in goals:
        print(f"  {g}: {sum(1 for r in rows if num(r[idx[g]]) == 1)}")
    res = []
    for h in header:
        if h in goals or not h[0].isupper() or h.endswith("X"):
            continue
        vals = [num(r[idx[h]]) if idx[h] < len(r) else None for r in rows]
        b = best_split(vals, y)
        if b:
            res.append((b[0], h, b))
    res.sort(reverse=True)
    factors = []
    print("\nMetrics that best separate smelly methods:")
    for g, h, b in res[:6]:
        _, lo, hi, hr, lr, cnt = b
        print(f"  {h} in [{lo:g}, {hi:g}]: smelly rate {hr:.1%} vs {lr:.1%} elsewhere ({cnt} methods), gain {g:.4f}")
        factors.append({"column": h, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
