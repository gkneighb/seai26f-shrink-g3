import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def best_range(vals, y, base, minsup):
    pairs = [(v, t) for v, t in zip(vals, y) if v is not None]
    if not pairs:
        return None
    uniq = sorted(set(v for v, _ in pairs))
    if len(uniq) < 2:
        return None
    if len(uniq) > 40:
        cands = sorted(set(uniq[int(i * (len(uniq) - 1) / 39)] for i in range(40)))
    else:
        cands = uniq
    lo_all, hi_all = uniq[0], uniq[-1]
    ranges = []
    for t in cands:
        ranges.append((lo_all, t))
        ranges.append((t, hi_all))
        ranges.append((t, t))
    best = None
    for lo, hi in ranges:
        if lo == lo_all and hi == hi_all:
            continue
        n = k = 0
        for v, t in pairs:
            if lo <= v <= hi:
                n += 1
                k += t
        if n < minsup:
            continue
        rate = k / n
        score = (rate - base) * math.sqrt(n)
        if best is None or score > best[0]:
            best = (score, lo, hi, n, rate)
    return best


def analyse(path, picks):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    y = []
    for r in rows:
        y.append(1 if any(num(r[g]) == 1 for g in goals) else 0)
    N = len(rows)
    base = sum(y) / N if N else 0
    print(f"{N} methods, {sum(y)} smelly ({base:.1%}) [Is_LM+ or Is_FE+]")
    for g in goals:
        print(f"  {header[g]}: {sum(1 for r in rows if num(r[g]) == 1)}")
    res = []
    minsup = max(5, int(0.02 * N))
    for i, h in enumerate(header):
        if i in goals or h.endswith("X") or not h[:1].isupper():
            continue
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        b = best_range(vals, y, base, minsup)
        if b and b[0] > 0:
            res.append((b[0], h, b[1], b[2], b[3], b[4]))
    res.sort(reverse=True)
    top = res[:6]
    print("\nMetrics most associated with smelly methods:")
    factors = []
    for s, h, lo, hi, n, rate in top:
        print(f"  {h} in [{lo:g}, {hi:g}]: {n} methods, {rate:.1%} smelly (base {base:.1%})")
        if lo == hi:
            factors.append({"column": h, "value": lo})
        else:
            factors.append({"column": h, "lo": lo, "hi": hi})
    if picks:
        print("\nRequested rows:")
        for p in picks:
            if 0 <= p < N:
                print(f"  row {p}: smelly={y[p]}")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    path = sys.argv[1]
    picks = []
    for a in sys.argv[2:]:
        try:
            picks.append(int(a))
        except ValueError:
            pass
    analyse(path, picks)


if __name__ == "__main__":
    main()
