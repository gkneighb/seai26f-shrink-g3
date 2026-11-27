import csv
import json
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h[:1].isupper():
            feats.append(i)
    return goals, feats


def goal_score(row, header, goals):
    s = 0.0
    for i in goals:
        v = num(row[i])
        if v is None:
            continue
        s += v if header[i].endswith("+") else -v
    return s


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return 0.0, 1.0
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, (var ** 0.5) or 1.0


def analyse(path, ia, ib):
    header, rows = load(path)
    goals, feats = roles(header)
    smelly = [r for r in rows if goal_score(r, header, goals) > 0]
    clean = [r for r in rows if goal_score(r, header, goals) <= 0]
    effect = {}
    mu = {}
    sd = {}
    for i in feats:
        m, s = stats([num(r[i]) for r in rows])
        mu[i], sd[i] = m, s
        ms, _ = stats([num(r[i]) for r in smelly])
        mc, _ = stats([num(r[i]) for r in clean])
        effect[i] = (ms - mc) / s if smelly and clean else 0.0

    def contrib(row, i):
        v = num(row[i])
        if v is None:
            return 0.0
        return effect[i] * (v - mu[i]) / sd[i]

    ra, rb = rows[ia], rows[ib]
    ga, gb = goal_score(ra, header, goals), goal_score(rb, header, goals)
    ca = sum(contrib(ra, i) for i in feats)
    cb = sum(contrib(rb, i) for i in feats)
    if ga != gb:
        better = "a" if ga > gb else "b"
    else:
        better = "a" if ca >= cb else "b"

    diffs = []
    for i in feats:
        d = contrib(ra, i) - contrib(rb, i)
        if ra[i] != rb[i]:
            diffs.append((abs(d), i, d))
    diffs.sort(reverse=True)
    top = diffs[:5]

    print("Row a (%d): goals %s, smell-likeness score %.2f" % (
        ia, {header[i]: ra[i] for i in goals}, ca))
    print("Row b (%d): goals %s, smell-likeness score %.2f" % (
        ib, {header[i]: rb[i] for i in goals}, cb))
    print("Row %s is more smelly (better for finding smells)." % better)
    print("Metrics that most separate the two methods (and how they relate to smelly methods):")
    reasons = []
    for _, i, d in top:
        direction = "higher" if effect[i] > 0 else "lower"
        print("  %s: a=%s b=%s (smelly methods tend to have %s values; pushes toward %s)" % (
            header[i], ra[i], rb[i], direction, "a" if d > 0 else "b"))
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print("To act: reduce the metrics above that are high in the flagged method "
          "(e.g. size, complexity, foreign data access) by extracting or moving code.")
    return better, reasons


def main():
    path = sys.argv[1]
    ia = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ib = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, reasons = analyse(path, ia, ib)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
