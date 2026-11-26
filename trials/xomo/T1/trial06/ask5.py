import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def parse(header, rows):
    cols = []
    for i, h in enumerate(header):
        ignore = h.endswith("X")
        goal = h.endswith("+") or h.endswith("-")
        numeric = h[0].isupper()
        cols.append((i, h, ignore, goal, numeric))
    data = []
    for r in rows:
        d = []
        for i, h, ig, g, num in cols:
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                d.append(None)
            elif num:
                try:
                    d.append(float(v))
                except ValueError:
                    d.append(None)
            else:
                d.append(v)
        data.append(d)
    return cols, data


def bad_flags(cols, data):
    goals = [c for c in cols if c[3] and not c[2]]
    scores = [0.0] * len(data)
    for i, h, _, _, _ in goals:
        vals = [r[i] for r in data if r[i] is not None]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        for k, r in enumerate(data):
            if r[i] is None:
                continue
            x = (r[i] - lo) / span
            if h.endswith("+"):
                x = 1 - x
            scores[k] += x
    order = sorted(scores)
    cut = order[int(len(order) * 0.75)] if order else 0
    return [s > cut or (s == cut and s > order[0]) and False for s in scores], scores


def cands(vals, numeric):
    d = sorted(set(vals))
    if not numeric:
        return [("v", x, x) for x in d]
    if len(d) > 12:
        sv = sorted(vals)
        d = sorted(set(sv[int(len(sv) * q / 10)] for q in range(0, 10)) | {sv[-1]})
    out = []
    for a in range(len(d)):
        for b in range(a, len(d)):
            out.append(("r", d[a], d[b]))
    return out


def analyze(path, subset=None):
    header, rows = load(path)
    cols, data = parse(header, rows)
    idx = list(range(len(data))) if not subset else [k for k in subset if 0 <= k < len(data)]
    data = [data[k] for k in idx]
    n = len(data)
    if n == 0:
        print("No rows")
        print("RESULT " + json.dumps({"factors": []}))
        return
    bad, scores = bad_flags(cols, data)
    nb = sum(bad)
    base = nb / n
    print(f"{n} plans analysed; {nb} worst plans (top quartile of combined normalised "
          f"EFFORT/MONTHS/DEFECTS/RISKS) ; base rate {base:.2f}")
    found = []
    for i, h, ig, g, num in cols:
        if ig or g or h == "DATA":
            continue
        pairs = [(r[i], b) for r, b in zip(data, bad) if r[i] is not None]
        if len(pairs) < 10:
            continue
        vals = [p[0] for p in pairs]
        best = None
        for kind, a, b in cands(vals, num):
            inn = [bd for v, bd in pairs if a <= v <= b] if num else [bd for v, bd in pairs if v == a]
            m = len(inn)
            if m < max(5, 0.1 * len(pairs)) or m == len(pairs):
                continue
            prec = sum(inn) / m
            if prec <= base * 1.2:
                continue
            sc = (prec - base) * math.sqrt(m)
            if best is None or sc > best[0]:
                best = (sc, kind, a, b, prec, m)
        if best:
            found.append((best, h, num))
    found.sort(key=lambda t: -t[0][0])
    factors = []
    print("Factors common among bad plans:")
    for (sc, kind, a, b, prec, m), h, num in found[:6]:
        if num:
            fa = int(a) if a == int(a) else a
            fb = int(b) if b == int(b) else b
            factors.append({"column": h, "lo": fa, "hi": fb})
            print(f"  {h} in [{fa}, {fb}]: {prec:.0%} bad vs {base:.0%} overall ({m} plans)")
        else:
            factors.append({"column": h, "value": a})
            print(f"  {h} = {a}: {prec:.0%} bad vs {base:.0%} overall ({m} plans)")
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = [int(x) for x in sys.argv[2:]]
        except ValueError:
            subset = None
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
