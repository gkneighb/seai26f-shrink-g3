import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def analyse(path, only=None, k=10):
    header, rows = load(path)
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if not h[0].isupper():
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        else:
            inputs.append(i)
    data = [[num(r[i]) if i < len(r) else None for i in range(len(header))] for r in rows]
    n = len(data)

    def scale(cols):
        sc = {}
        for c in cols:
            vals = [d[c] for d in data if d[c] is not None]
            if vals:
                lo, hi = min(vals), max(vals)
                sc[c] = (lo, (hi - lo) or 1.0)
            else:
                sc[c] = (0, 1.0)
        return sc

    isc = scale(inputs)
    gsc = scale(goals)
    # robust goal spread
    gspread = {}
    for g in goals:
        vals = sorted(d[g] for d in data if d[g] is not None)
        if len(vals) > 4:
            iqr = vals[3 * len(vals) // 4] - vals[len(vals) // 4]
        else:
            iqr = 0
        gspread[g] = iqr or gsc[g][1]

    def dist(a, b):
        s, m = 0.0, 0
        for c in inputs:
            x, y = a[c], b[c]
            if x is None or y is None:
                continue
            s += abs(x - y) / isc[c][1]
            m += 1
        return s / m if m else 1e9

    scores = []
    for i in range(n):
        ds = sorted((dist(data[i], data[j]), j) for j in range(n) if j != i)
        nb = [j for _, j in ds[:k]]
        sc = 0.0
        detail = {}
        for g in goals:
            v = data[i][g]
            ref = [data[j][g] for j in nb if data[j][g] is not None]
            if v is None or not ref:
                continue
            r = abs(v - median(ref)) / gspread[g]
            detail[header[g]] = round(r, 3)
            sc += r
        scores.append((sc, i, detail))

    cand = scores
    if only:
        s = set(only)
        cand = [t for t in scores if t[1] in s]
    cand = sorted(cand, key=lambda t: -t[0])
    top = cand[:5]
    print("Plans whose goal values (effort, months, defects, risks) differ most from")
    print("those of the most similar plans (by inputs) - i.e. numbers that don't fit the plan:")
    for sc, i, d in top:
        print("row %d: strangeness %.3f; per-goal deviation %s" % (i, sc, d))
    return [i for _, i, _ in top]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py file.csv [rows]")
        return
    only = None
    if len(sys.argv) > 2:
        try:
            only = [int(x) for x in sys.argv[2:]]
        except ValueError:
            only = None
    top = analyse(sys.argv[1], only)
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
