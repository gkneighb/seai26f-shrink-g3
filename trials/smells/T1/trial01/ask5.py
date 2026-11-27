import csv, sys, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def best_interval(vals, ys, base):
    pts = [(v, y) for v, y in zip(vals, ys) if v is not None]
    if len(pts) < 10:
        return None
    distinct = sorted(set(v for v, _ in pts))
    if len(distinct) < 2:
        return None
    if len(distinct) > 25:
        sv = sorted(v for v, _ in pts)
        cands = sorted(set(sv[int(len(sv) * q / 25)] for q in range(1, 25)))
    else:
        cands = distinct
    mn, mx = distinct[0], distinct[-1]
    opts = []
    for t in cands:
        opts.append((t, mx))
        opts.append((mn, t))
    if len(distinct) <= 25:
        for t in distinct:
            opts.append((t, t))
    best = None
    for lo, hi in opts:
        n = k = 0
        for v, y in pts:
            if lo <= v <= hi:
                n += 1
                k += y
        if n < max(5, 0.01 * len(pts)) or n == len(pts):
            continue
        p = k / n
        s = (p - base) * math.sqrt(n)
        if best is None or s > best[0]:
            best = (s, lo, hi, p, n)
    return best


def main():
    header, rows = load(sys.argv[1])
    idx = {h: i for i, h in enumerate(header)}
    lm, fe = idx["Is_LM+"], idx["Is_FE+"]
    ys = []
    for r in rows:
        ys.append(1 if (num(r[lm]) == 1 or num(r[fe]) == 1) else 0)
    base = sum(ys) / max(1, len(ys))
    print(f"{len(rows)} methods, {sum(ys)} smelly ({base:.1%}: LM+ or FE+)")
    res = []
    for h in header:
        if h in ("Is_LM+", "Is_FE+") or h.endswith("X") or not h[0].isupper():
            continue
        vals = [num(r[idx[h]]) if idx[h] < len(r) else None for r in rows]
        b = best_interval(vals, ys, base)
        if b and b[0] > 0:
            res.append((b[0], h, b))
    res.sort(reverse=True)
    factors = []
    for s, h, b in res[:6]:
        _, lo, hi, p, n = b
        lo = int(lo) if lo == int(lo) else lo
        hi = int(hi) if hi == int(hi) else hi
        print(f"{h} in [{lo}, {hi}]: {n} methods, {p:.1%} smelly (base {base:.1%})")
        factors.append({"column": h, "lo": lo, "hi": hi})
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                i = int(a)
                print(f"row {i}: smelly={ys[i]}")
            except Exception:
                pass
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
