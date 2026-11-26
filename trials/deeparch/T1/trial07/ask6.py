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
    try:
        v = float(s)
        if math.isnan(v):
            return None
        return v
    except (ValueError, TypeError):
        return None


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / n)
    sy = math.sqrt(sum((y - my) ** 2 for y in ys) / n)
    if sx == 0 or sy == 0:
        return 0.0, sx
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    return cov / (sx * sy), sx


def analyse(path, ia, ib):
    header, rows = load(path)
    goal = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = i
    ra, rb = rows[ia], rows[ib]
    ga, gb = num(ra[goal]), num(rb[goal])
    if ga is None and gb is None:
        better = "a"
    elif gb is None:
        better = "a"
    elif ga is None:
        better = "b"
    else:
        better = "a" if ga <= gb else "b"
    delta = (gb - ga) if (ga is not None and gb is not None) else 0.0

    cands = []
    for i, h in enumerate(header):
        if i == goal or h.endswith("X"):
            continue
        va, vb = ra[i], rb[i]
        if va == vb or va == "?" or vb == "?":
            continue
        pairs = []
        for r in rows:
            if i < len(r) and goal < len(r):
                x, y = num(r[i]), num(r[goal])
                if x is not None and y is not None:
                    pairs.append((x, y))
        xa, xb = num(va), num(vb)
        pred = 0.0
        if xa is not None and xb is not None and pairs:
            r, sx = pearson([p[0] for p in pairs], [p[1] for p in pairs])
            if sx > 0:
                gs = math.sqrt(sum((p[1] - sum(q[1] for q in pairs) / len(pairs)) ** 2
                                   for p in pairs) / len(pairs))
                pred = r * (xb - xa) / sx * gs
        if pred != 0 and (pred > 0) == (delta > 0):
            cands.append((abs(pred), h, va, vb))
    cands.sort(reverse=True)

    reasons = []
    if goal is not None:
        reasons.append({"column": header[goal], "a": ra[goal], "b": rb[goal]})
    for _, h, va, vb in cands[:3]:
        reasons.append({"column": h, "a": va, "b": vb})

    print(f"Row {ia} (a) vs row {ib} (b), goal {header[goal]} (lower is better).")
    print(f"Bill a = {ra[goal]}, bill b = {rb[goal]}; launch config {better}.")
    if len(reasons) > 1:
        print("Settings that differ and are associated with the lower bill:")
        for r in reasons[1:]:
            print(f"  {r['column']}: a={r['a']}, b={r['b']}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    path = sys.argv[1]
    ia = int(sys.argv[2])
    ib = int(sys.argv[3])
    analyse(path, ia, ib)


if __name__ == "__main__":
    main()
