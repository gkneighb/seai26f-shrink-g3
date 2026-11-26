import sys, csv, json

GOALS = ["Is_LM+", "Is_FE+"]


def load(path, only=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def gini_gain(n, p, n_in, p_in):
    def g(a, b):
        return 0 if a == 0 else 2 * (b / a) * (1 - b / a) * a
    return (g(n, p) - g(n_in, p_in) - g(n - n_in, p - p_in)) / n


def best_split(vals, ys):
    pairs = sorted((v, y) for v, y in zip(vals, ys) if v is not None)
    n = len(pairs)
    if n < 2:
        return None
    p = sum(y for _, y in pairs)
    if p == 0 or p == n:
        return None
    best = None
    cum = 0
    for i in range(n - 1):
        cum += pairs[i][1]
        if pairs[i][0] == pairs[i + 1][0]:
            continue
        t = (pairs[i][0] + pairs[i + 1][0]) / 2
        gain = gini_gain(n, p, i + 1, cum)
        low_rate = cum / (i + 1)
        high_rate = (p - cum) / (n - i - 1)
        side = "hi" if high_rate > low_rate else "lo"
        if best is None or gain > best[0]:
            best = (gain, t, side, low_rate, high_rate)
    if best is None:
        return None
    gain, t, side, lr, hr = best
    lo_v, hi_v = pairs[0][0], pairs[-1][0]
    if side == "hi":
        lo = min(v for v, _ in pairs if v > t)
        return gain, lo, hi_v, hr, lr
    hi = max(v for v, _ in pairs if v < t)
    return gain, lo_v, hi, lr, hr


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, rows = load(path, only or None)
    idx = {h: i for i, h in enumerate(header)}
    gi = [idx[g] for g in GOALS if g in idx]
    ys = []
    for r in rows:
        ys.append(1 if any(num(r[i]) == 1 for i in gi) else 0)
    n = len(rows)
    p = sum(ys)
    print(f"{n} methods, {p} smelly ({100*p/max(n,1):.1f}%) [Is_LM+ or Is_FE+]")
    for g in GOALS:
        if g in idx:
            print(f"  {g}: {sum(1 for r in rows if num(r[idx[g]]) == 1)}")
    res = []
    for i, h in enumerate(header):
        if h in GOALS or not h[:1].isupper() or h.endswith("X"):
            continue
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        b = best_split(vals, ys)
        if b:
            res.append((b[0], h, b[1], b[2], b[3], b[4]))
    res.sort(reverse=True)
    factors = []
    print("Metrics that best separate smelly methods (smell rate inside vs outside range):")
    for gain, h, lo, hi, rin, rout in res[:6]:
        print(f"  {h} in [{lo:g}, {hi:g}]: {100*rin:.1f}% smelly vs {100*rout:.1f}% outside (gain {gain:.4f})")
        if lo == hi:
            factors.append({"column": h, "value": lo})
        else:
            factors.append({"column": h, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
