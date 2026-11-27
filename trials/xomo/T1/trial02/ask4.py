import csv
import json
import math
import sys


def parse(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X") and h[0].isupper():
            continue
        if h.endswith("+"):
            goals.append((i, 1))
        elif h.endswith("-"):
            goals.append((i, -1))
        else:
            feats.append(i)
    return feats, goals


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def scores(goal_rows, signs):
    n = len(signs)
    lo = [min(g[j] for g in goal_rows) for j in range(n)]
    hi = [max(g[j] for g in goal_rows) for j in range(n)]
    out = []
    for g in goal_rows:
        t = 0.0
        for j in range(n):
            r = hi[j] - lo[j]
            v = 0.0 if r == 0 else (g[j] - lo[j]) / r
            if signs[j] > 0:
                v = 1 - v
            t += v * v
        out.append(math.sqrt(t / n))
    return out


def dist(a, b, rng):
    d = 0.0
    for x, y, r in zip(a, b, rng):
        if x is None or y is None:
            d += 0.25
        elif r > 0:
            d += ((x - y) / r) ** 2
    return d


def run(path):
    header, rows = parse(path)
    feats, goals = roles(header)
    signs = [s for _, s in goals]
    hist_x, hist_g = [], []
    flagged = []
    k = 5
    for idx, r in enumerate(rows):
        x = [num(r[i]) if i < len(r) else None for i in feats]
        if len(hist_x) >= 8:
            sc = scores(hist_g, signs)
            ss = sorted(sc)
            thr = ss[max(0, int(len(ss) * 0.25) - 1)]
            rng = []
            for j in range(len(feats)):
                vals = [h[j] for h in hist_x if h[j] is not None]
                rng.append((max(vals) - min(vals)) if vals else 0)
            ds = sorted((dist(x, h, rng), s) for h, s in zip(hist_x, sc))
            nb = ds[:k]
            pred = sum(s for _, s in nb) / len(nb)
            if pred <= thr:
                flagged.append(idx)
        g = [num(r[i]) if i < len(r) else None for i, _ in goals]
        if all(v is not None for v in g):
            hist_x.append(x)
            hist_g.append(g)
    return len(rows), flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    total, flagged = run(sys.argv[1])
    print("Rows seen: %d; flagged as likely top-quarter plans: %d" % (total, len(flagged)))
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                n = int(a)
            except ValueError:
                continue
            print("row %d: %s" % (n, "looks like one of the best" if n in flagged else "not flagged"))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
