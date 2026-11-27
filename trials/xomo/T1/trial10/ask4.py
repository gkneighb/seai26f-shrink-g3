import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        h = h.strip()
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, h[-1]))
        else:
            feats.append((i, h[0].isupper()))
    return feats, goals


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def sym(v):
    v = v.strip()
    return None if v in ("?", "") else v


def run(path):
    header, rows = load(path)
    feats, goals = roles(header)
    feat_vals = []
    goal_vals = []
    for r in rows:
        r = r + ["?"] * (len(header) - len(r))
        fv = []
        for i, isnum in feats:
            fv.append(num(r[i]) if isnum else sym(r[i]))
        feat_vals.append(fv)
        goal_vals.append([num(r[i]) for i, _ in goals])

    flagged = []
    seen = []  # indices
    k = 5
    warm = 10
    for n in range(len(rows)):
        if len(seen) >= warm:
            # goal normalisation over seen rows
            ranges = []
            for g, (_, sign) in enumerate(goals):
                vs = [goal_vals[j][g] for j in seen if goal_vals[j][g] is not None]
                if vs:
                    ranges.append((min(vs), max(vs)))
                else:
                    ranges.append((0, 1))

            def score(j):
                tot, c = 0.0, 0
                for g, (_, sign) in enumerate(goals):
                    v = goal_vals[j][g]
                    if v is None:
                        continue
                    lo, hi = ranges[g]
                    x = (v - lo) / (hi - lo) if hi > lo else 0.0
                    if sign == "+":
                        x = 1 - x
                    tot += x
                    c += 1
                return tot / c if c else 0.5

            scores = {j: score(j) for j in seen}
            ss = sorted(scores.values())
            thresh = ss[max(0, int(len(ss) * 0.25) - 1)]
            # feature ranges
            franges = []
            for fi, (_, isnum) in enumerate(feats):
                if isnum:
                    vs = [feat_vals[j][fi] for j in seen if feat_vals[j][fi] is not None]
                    franges.append((min(vs), max(vs)) if vs else (0, 1))
                else:
                    franges.append(None)

            def dist(a, b):
                d, c = 0.0, 0
                for fi, (_, isnum) in enumerate(feats):
                    x, y = a[fi], b[fi]
                    if x is None or y is None:
                        continue
                    if isnum:
                        lo, hi = franges[fi]
                        w = hi - lo
                        d += ((x - y) / w) ** 2 if w > 0 else 0.0
                    else:
                        d += 0.0 if x == y else 1.0
                    c += 1
                return (d / c) if c else 1.0

            cur = feat_vals[n]
            nb = sorted(seen, key=lambda j: dist(cur, feat_vals[j]))[:k]
            pred = sum(scores[j] for j in nb) / len(nb)
            if pred <= thresh:
                flagged.append(n)
        seen.append(n)

    print("Rows processed: %d" % len(rows))
    print("Flagged %d rows as likely top-quarter plans when they arrived." % len(flagged))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
