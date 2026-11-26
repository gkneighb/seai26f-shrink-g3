import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def pearson(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    n = len(pairs)
    if n < 3:
        return 0.0
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = []
    feats = []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name[0].isupper() is False:
            continue
        if name.endswith("+") or name.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)

    def gscore(r):
        t = 0.0
        for g in goals:
            v = num(r[g])
            if v is None:
                continue
            t += v if header[g].endswith("+") else -v
        return t

    scores = [gscore(r) for r in rows]
    ra, rb = rows[ia], rows[ib]
    sa, sb = scores[ia], scores[ib]
    better = "a" if sa >= sb else "b"

    cand = []
    for c in feats:
        col = [num(r[c]) if c < len(r) else None for r in rows]
        va, vb = num(ra[c]), num(rb[c])
        if va is None or vb is None or va == vb:
            continue
        known = [v for v in col if v is not None]
        rng = max(known) - min(known) if known else 0
        if rng <= 0:
            continue
        corr = pearson(col, scores)
        weight = abs(va - vb) / rng * abs(corr)
        if weight > 0:
            cand.append((weight, c, corr))
    cand.sort(reverse=True)
    top = cand[:5]

    print("Row a (%d): goal score %g; row b (%d): goal score %g" % (ia, sa, ib, sb))
    for g in goals:
        print("  %s: a=%s b=%s" % (header[g], ra[g], rb[g]))
    print("Row %s is the more smelly method (higher is better)." % better)
    print("Main factors separating the two methods:")
    reasons = []
    for w, c, corr in top:
        direction = "higher values go with more smells" if corr > 0 else "higher values go with fewer smells"
        print("  %s: a=%s b=%s (%s)" % (header[c], ra[c], rb[c], direction))
        reasons.append({"column": header[c], "a": ra[c], "b": rb[c]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
