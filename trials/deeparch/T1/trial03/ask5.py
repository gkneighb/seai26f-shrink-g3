import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def roles(header):
    out = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        out.append(i)
    return out


def analyse(header, rows, picked):
    gi = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-"):
            gi = i
    data = []
    for n, r in enumerate(rows):
        try:
            g = float(r[gi])
        except (ValueError, IndexError):
            continue
        data.append((n, r, g))
    gs = [d[2] for d in data]
    N = len(gs)
    mean = sum(gs) / N
    sd = math.sqrt(sum((g - mean) ** 2 for g in gs) / max(N - 1, 1)) or 1.0
    srt = sorted(gs)
    thr = srt[int(0.75 * (N - 1))]
    if picked:
        pset = set(picked)
        exp = [d for d in data if d[0] in pset]
    else:
        exp = [d for d in data if d[2] >= thr]
    print("Goal: %s (lower is better). Rows: %d, mean %.4g, median %.4g, max %.4g"
          % (header[gi], N, mean, srt[N // 2], srt[-1]))
    print("Expensive group: %d rows (%s)" % (
        len(exp), "requested rows" if picked else "top quartile, bill >= %.4g" % thr))
    cand = []
    for ci in roles(header):
        if ci == gi:
            continue
        groups = {}
        for n, r, g in data:
            if ci < len(r) and r[ci] != "?":
                groups.setdefault(r[ci], []).append(g)
        expc = {}
        for n, r, g in exp:
            if ci < len(r) and r[ci] != "?":
                expc[r[ci]] = expc.get(r[ci], 0) + 1
        for v, vs in groups.items():
            if len(vs) < 3:
                continue
            m = sum(vs) / len(vs)
            z = (m - mean) / (sd / math.sqrt(len(vs)))
            share = expc.get(v, 0) / len(vs)
            cand.append((z, ci, v, len(vs), m, share))
    cand.sort(key=lambda c: -c[0])
    best = {}
    for c in cand:
        if c[0] > 0 and c[1] not in best:
            best[c[1]] = c
    top = sorted(best.values(), key=lambda c: -c[0])[:6]
    print("\nKnob settings most associated with high bills:")
    for z, ci, v, n, m, share in top:
        print("  %s = %s: %d runs, mean bill %.4g (overall %.4g), %.0f%% are expensive, z=%.1f"
              % (header[ci], v, n, m, mean, 100 * share, z))
    return [{"column": header[c[1]], "value": c[2]} for c in top]


def main():
    header, rows = load(sys.argv[1])
    picked = []
    for a in sys.argv[2:]:
        try:
            picked.append(int(a))
        except ValueError:
            pass
    factors = analyse(header, rows, picked)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
