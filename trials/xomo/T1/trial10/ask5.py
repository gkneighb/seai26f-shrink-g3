import sys, csv, json


def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def analyse(header, rows):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h != "DATA":
            feats.append(i)
    # normalise goals
    stats = {}
    for g in goals:
        vals = [num(r[g]) for r in rows if g < len(r) and num(r[g]) is not None]
        stats[g] = (min(vals), max(vals)) if vals else (0, 1)
    scores = []
    for r in rows:
        s, n = 0.0, 0
        for g in goals:
            v = num(r[g]) if g < len(r) else None
            if v is None:
                continue
            lo, hi = stats[g]
            x = (v - lo) / (hi - lo) if hi > lo else 0
            if header[g].endswith("+"):
                x = 1 - x
            s += x
            n += 1
        scores.append(s / n if n else 0)
    order = sorted(scores)
    cut = order[int(len(order) * 0.75)] if order else 0
    bad = [s > cut for s in scores]
    if not any(bad):
        bad = [s >= cut for s in scores]
    B = sum(bad)
    G = len(bad) - B
    results = []
    for c in feats:
        col = [r[c] if c < len(r) else "?" for r in rows]
        isnum = all(v == "?" or num(v) is not None for v in col)
        best = None

        def sc(mask):
            b = sum(1 for m, k in zip(mask, bad) if m and k)
            g = sum(1 for m, k in zip(mask, bad) if m and not k)
            if b == 0:
                return 0, b, g
            prec = b / (b + g)
            base = B / (B + G) if B + G else 1
            if prec <= base * 1.1:
                return 0, b, g
            return (b / B) * prec, b, g

        if isnum:
            vals = sorted(set(num(v) for v in col if v != "?"))
            if len(vals) > 12:
                step = len(vals) / 10.0
                vals = [vals[min(int(i * step), len(vals) - 1)] for i in range(10)]
                vals = sorted(set(vals))
            for i in range(len(vals)):
                for j in range(i, len(vals)):
                    a, z = vals[i], vals[j]
                    if j == len(vals) - 1:
                        z = float("inf")
                    mask = [v != "?" and a <= num(v) <= z for v in col]
                    s, b, g = sc(mask)
                    if best is None or s > best[0]:
                        hi = vals[j] if j < len(vals) - 1 else max(num(v) for v in col if v != "?")
                        best = (s, {"column": header[c], "lo": a, "hi": hi})
        else:
            for val in set(col):
                if val == "?":
                    continue
                mask = [v == val for v in col]
                s, b, g = sc(mask)
                if best is None or s > best[0]:
                    best = (s, {"column": header[c], "value": val})
        if best and best[0] > 0:
            results.append(best)
    results.sort(key=lambda x: -x[0])
    return results[:6], B, G


def main():
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()] or None
    header, rows = load(sys.argv[1], only)
    res, B, G = analyse(header, rows)
    print("Bad plans (worst quartile on combined normalised goals): %d of %d" % (B, B + G))
    print("Factors most common among bad plans:")
    factors = []
    for s, f in res:
        factors.append(f)
        if "value" in f:
            print("  %s = %s (score %.3f)" % (f["column"], f["value"], s))
        else:
            print("  %s in [%g, %g] (score %.3f)" % (f["column"], f["lo"], f["hi"], s))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
