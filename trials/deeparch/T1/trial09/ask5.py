import csv
import json
import sys
import math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def conv(s):
    v = num(s)
    if v is None:
        return s
    return int(v) if v == int(v) else v


def analyse(header, rows):
    gi = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")][0]
    cols = [i for i, h in enumerate(header)
            if i != gi and not h.endswith("X")]
    data = []
    for r in rows:
        if len(r) <= gi:
            continue
        y = num(r[gi])
        if y is None:
            continue
        data.append((r, y))
    n = len(data)
    ys = [y for _, y in data]
    mean = sum(ys) / n
    sst = sum((y - mean) ** 2 for y in ys) or 1e-12
    sd = math.sqrt(sst / n)
    minc = max(3, int(0.03 * n))
    results = []
    for i in cols:
        name = header[i]
        groups = {}
        isnum = name[0].isupper()
        if isnum:
            vals = sorted(num(r[i]) for r, _ in data if num(r[i]) is not None)
            if not vals:
                continue
            cuts = [vals[int(len(vals) * q / 4)] for q in range(1, 4)]
            for r, y in data:
                v = num(r[i])
                if v is None:
                    continue
                b = sum(v > c for c in cuts)
                groups.setdefault(b, []).append((v, y))
        else:
            for r, y in data:
                if r[i] == "?":
                    continue
                groups.setdefault(r[i], []).append((r[i], y))
        k = len(groups)
        tot = sum(len(g) for g in groups.values())
        if k < 2 or tot - k <= 0:
            continue
        ssb = 0
        stats = []
        for key, g in groups.items():
            m = sum(y for _, y in g) / len(g)
            ssb += len(g) * (m - mean) ** 2
            stats.append((m, len(g), key, g))
        r2 = ssb / sst
        adj = 1 - (1 - r2) * (tot - 1) / (tot - k)
        results.append((adj, name, isnum, stats))
    results.sort(key=lambda t: -t[0])
    return mean, sd, minc, results


def main():
    header, rows = load(sys.argv[1])
    mean, sd, minc, results = analyse(header, rows)
    print("Mean bill: %.4g (sd %.4g)" % (mean, sd))
    print("Knobs ranked by how much of the bill variation they explain (adjusted R^2):")
    for adj, name, isnum, stats in results:
        print("  %-22s %.3f" % (name, adj))
    cand = []
    extras = []
    for adj, name, isnum, stats in results:
        if adj < 0.02:
            continue
        good = [s for s in stats if s[1] >= minc]
        good.sort(key=lambda s: -s[0])
        if not good:
            continue
        print("\n%s: costliest settings" % name)
        for m, c, key, g in good[:3]:
            lab = key if not isnum else "%s..%s" % (min(v for v, _ in g), max(v for v, _ in g))
            print("  %s -> mean %.4g (n=%d)" % (lab, m, c))

        def make(s):
            m, c, key, g = s
            if isnum:
                return {"column": name, "lo": min(v for v, _ in g), "hi": max(v for v, _ in g)}
            return {"column": name, "value": conv(key)}
        cand.append(make(good[0]))
        for s in good[1:]:
            if s[0] > mean + 0.5 * sd:
                extras.append(make(s))
    factors = (cand + extras)[:6]
    print("\nExpensive runs are driven mainly by: " +
          "; ".join(f["column"] for f in factors))
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                print("row", a, rows[int(a)])
            except Exception:
                pass
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
