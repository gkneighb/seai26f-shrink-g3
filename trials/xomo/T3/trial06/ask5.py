import sys, csv, json

def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows

def num(s):
    try:
        return float(s)
    except Exception:
        return None

def analyse(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header) if i not in ignore and i not in goals]
    n = len(rows)
    # normalised goal score (all minimised)
    score = [0.0] * n
    for g in goals:
        vals = [num(r[g]) for r in rows]
        ok = [v for v in vals if v is not None]
        if not ok:
            continue
        lo, hi = min(ok), max(ok)
        span = (hi - lo) or 1.0
        for k, v in enumerate(vals):
            if v is not None:
                score[k] += (v - lo) / span
    order = sorted(range(n), key=lambda k: -score[k])
    nbad = max(1, n // 4)
    bad = [False] * n
    for k in order[:nbad]:
        bad[k] = True
    base = nbad / n
    cands = []
    for c in feats:
        name = header[c]
        isnum = name[0].isupper()
        col = [r[c] if c < len(r) else "?" for r in rows]
        if isnum:
            vals = [num(v) for v in col]
            uniq = sorted({v for v in vals if v is not None})
            if not uniq:
                continue
            if len(uniq) > 12:
                pts = sorted({uniq[min(len(uniq) - 1, int(len(uniq) * q / 10))] for q in range(10)} | {uniq[-1]})
                # bins as ranges between quantile points
                options = []
                for a in range(len(pts)):
                    for b in range(a, len(pts)):
                        options.append((pts[a], pts[b]))
            else:
                options = [(uniq[a], uniq[b]) for a in range(len(uniq)) for b in range(a, len(uniq))]
            for lo, hi in options:
                ins = [k for k, v in enumerate(vals) if v is not None and lo <= v <= hi]
                if len(ins) < max(3, 0.05 * n) or len(ins) > 0.8 * n:
                    continue
                b = sum(bad[k] for k in ins)
                prec = b / len(ins)
                cands.append((prec * (b / nbad), prec, c, {"column": name, "lo": lo, "hi": hi}))
        else:
            for v in {x for x in col if x != "?"}:
                ins = [k for k, x in enumerate(col) if x == v]
                if len(ins) < max(3, 0.05 * n) or len(ins) > 0.8 * n:
                    continue
                b = sum(bad[k] for k in ins)
                prec = b / len(ins)
                cands.append((prec * (b / nbad), prec, c, {"column": name, "value": v}))
    cands.sort(key=lambda x: -x[0])
    out, used = [], set()
    for s, prec, c, f in cands:
        if c in used or prec < 1.2 * base:
            continue
        used.add(c)
        out.append((prec, f))
        if len(out) == 6:
            break
    return base, out

def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, only)
    base, out = analyse(header, rows)
    print("Bad plans = worst 25%% on combined normalised effort, months, defects, risk (base rate %.2f)." % base)
    print("Conditions most common among the bad plans:")
    for prec, f in out:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in [%g, %g]" % (f["column"], f["lo"], f["hi"])
        print("  %s  (%.0f%% of matching plans are bad)" % (d, 100 * prec))
    print("RESULT " + json.dumps({"factors": [f for _, f in out]}))

if __name__ == "__main__":
    main()
