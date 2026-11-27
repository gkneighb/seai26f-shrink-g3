import csv
import json
import sys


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
    except (ValueError, TypeError):
        return None


def analyse(header, rows):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h[-1] in "+-":
            goals.append(i)
        elif h[-1] == "X":
            continue
        else:
            feats.append(i)
    # badness: mean of min-max normalised goals (all minimised, or maximised flipped)
    cols = {}
    for g in goals:
        vals = [num(r[g]) if g < len(r) else None for r in rows]
        known = [v for v in vals if v is not None]
        lo, hi = (min(known), max(known)) if known else (0, 1)
        span = (hi - lo) or 1.0
        norm = []
        for v in vals:
            if v is None:
                norm.append(None)
                continue
            x = (v - lo) / span
            if header[g].endswith("+"):
                x = 1 - x
            norm.append(x)
        cols[g] = norm
    bad_score = []
    for k in range(len(rows)):
        xs = [cols[g][k] for g in goals if cols[g][k] is not None]
        bad_score.append(sum(xs) / len(xs) if xs else 0)
    order = sorted(range(len(rows)), key=lambda k: -bad_score[k])
    nbad = max(1, len(rows) // 4)
    bad = set(order[:nbad])
    nrest = max(1, len(rows) - nbad)

    results = []
    for c in feats:
        name = header[c]
        isnum = name[0].isupper()
        vals = [r[c] if c < len(r) else "?" for r in rows]
        best = None

        def consider(test, desc):
            nonlocal best
            b = sum(1 for k in bad if test(vals[k]))
            r = sum(1 for k in range(len(rows)) if k not in bad and test(vals[k]))
            if b == 0:
                return
            bf, rf = b / nbad, r / nrest
            s = bf * bf / (bf + rf)
            if best is None or s > best[0]:
                best = (s, bf, rf, desc)

        if isnum:
            nv = sorted({num(v) for v in vals if num(v) is not None})
            if not nv:
                continue
            if len(nv) > 10:
                edges = sorted({nv[int(i * (len(nv) - 1) / 10)] for i in range(11)})
            else:
                edges = nv
            for i in range(len(edges)):
                for j in range(i, len(edges)):
                    a, z = edges[i], edges[j]
                    if i == 0 and j == len(edges) - 1:
                        continue
                    consider(lambda v, a=a, z=z: num(v) is not None and a <= num(v) <= z,
                             {"column": name, "lo": a, "hi": z})
        else:
            for u in sorted({v for v in vals if v != "?"}):
                consider(lambda v, u=u: v == u, {"column": name, "value": u})
        if best:
            results.append(best)
    results.sort(key=lambda t: -t[0])
    return results, nbad, len(rows)


def main():
    if len(sys.argv) < 2:
        print("usage: script csv [rows]")
        return
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()] or None
    header, rows = load(sys.argv[1], only)
    results, nbad, n = analyse(header, rows)
    print(f"Bad plans = worst {nbad} of {n} rows by average normalised effort, months, defects, risks.")
    print("Settings most over-represented among bad plans (vs the rest):")
    out = []
    for s, bf, rf, d in results[:6]:
        if s <= 0:
            continue
        cond = d["column"] + (f" = {d['value']}" if "value" in d else f" in [{d['lo']}, {d['hi']}]")
        print(f"  {cond}: in {bf:.0%} of bad plans, {rf:.0%} of others")
        out.append(d)
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
