import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def prep(header, rows):
    cols = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        cols.append(i)
    goals = [i for i in cols if header[i][-1] in "+-"]
    feats = [i for i in cols if i not in goals]
    return feats, goals


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def percentile_scores(rows, goals, header):
    n = len(rows)
    score = [0.0] * n
    used = 0
    for g in goals:
        vals = [num(r[g]) if g < len(r) else None for r in rows]
        idx = [i for i in range(n) if vals[i] is not None]
        if not idx:
            continue
        used += 1
        sign = 1 if header[g].endswith("-") else -1
        idx.sort(key=lambda i: sign * vals[i])
        m = len(idx)
        for rank, i in enumerate(idx):
            score[i] += rank / max(1, m - 1)
    return [s / max(1, used) for s in score]


def f1(tp, sel, tot):
    if sel == 0 or tp == 0 or tot == 0:
        return 0.0
    p = tp / sel
    r = tp / tot
    return 2 * p * r / (p + r)


def analyse(header, rows):
    feats, goals = prep(header, rows)
    n = len(rows)
    score = percentile_scores(rows, goals, header)
    order = sorted(range(n), key=lambda i: -score[i])
    k = max(1, n // 4)
    bad = set(order[:k])
    base = len(bad) / n
    results = []
    for c in feats:
        raw = [(i, rows[i][c]) for i in range(n) if c < len(rows[i]) and rows[i][c] != "?"]
        if not raw:
            continue
        nums = [num(v) for _, v in raw]
        isnum = header[c][0].isupper() and all(x is not None for x in nums)
        best = None
        if isnum:
            vals = sorted(set(nums))
            if len(vals) > 20:
                cand = [vals[int(j * (len(vals) - 1) / 19)] for j in range(20)]
                cand = sorted(set(cand))
            else:
                cand = vals
            pts = [(num(v), i in bad) for i, v in raw]
            tot = sum(b for _, b in pts)
            for a in range(len(cand)):
                for b in range(a, len(cand)):
                    lo, hi = cand[a], cand[b]
                    if lo == cand[0] and hi == cand[-1]:
                        continue
                    sel = tp = 0
                    for x, isb in pts:
                        if lo <= x <= hi:
                            sel += 1
                            tp += isb
                    s = f1(tp, sel, tot)
                    if sel and tp / sel > base and (best is None or s > best[0]):
                        best = (s, {"column": header[c], "lo": lo, "hi": hi}, tp / sel, sel)
        else:
            tot = sum(1 for i, _ in raw if i in bad)
            for v in set(v for _, v in raw):
                sel = sum(1 for _, x in raw if x == v)
                tp = sum(1 for i, x in raw if x == v and i in bad)
                s = f1(tp, sel, tot)
                if sel and tp / sel > base and (best is None or s > best[0]):
                    best = (s, {"column": header[c], "value": v}, tp / sel, sel)
        if best:
            results.append(best)
    results.sort(key=lambda t: -t[0])
    return bad, base, results[:6]


def main():
    header, rows = load(sys.argv[1])
    if len(sys.argv) > 2:
        want = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < len(rows):
                    want.append(int(t))
        if want:
            rows = [rows[i] for i in want]
    bad, base, res = analyse(header, rows)
    print("Bad plans = worst quarter overall (mean percentile rank across effort, months, defects, risk).")
    print("Bad rows: %d of %d (base rate %.2f)" % (len(bad), len(rows), base))
    print("Features most common among bad plans:")
    factors = []
    for s, f, prec, sel in res:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in [%g, %g]" % (f["column"], f["lo"], f["hi"])
        print("  %s: %.0f%% of matching plans are bad (%d plans)" % (d, prec * 100, sel))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
