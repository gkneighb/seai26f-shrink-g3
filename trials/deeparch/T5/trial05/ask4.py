import sys
from ezr import csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def predict(xs, hist, lo, hi, k=5):
    ds = []
    for x, y in hist:
        d = 0.0
        for j, (a, b) in enumerate(zip(xs, x)):
            if a == "?" or b == "?" or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                d += 1 if a != b else 0
            else:
                r = (hi[j] - lo[j]) or 1
                d += ((a - b) / r) ** 2
        ds.append((d, y))
    ds.sort(key=lambda t: t[0])
    near = ds[:k]
    w = [1 / (d + 1e-6) for d, _ in near]
    return sum(wi * y for wi, (_, y) in zip(w, near)) / sum(w)


def run(path, only=None):
    names, rows = load(path)
    xi = [i for i, n in enumerate(names) if not n.endswith(("+", "-", "X"))]
    yi = len(names) - 1
    for i, n in enumerate(names):
        if n.endswith(("+", "-")):
            yi = i
    order = list(range(len(rows))) if only is None else [r for r in only if 0 <= r < len(rows)]
    hist, ys, flagged = [], [], []
    lo, hi = {}, {}
    warm = 8
    for n in order:
        row = rows[n]
        xs = [row[i] for i in xi]
        if len(hist) >= warm:
            sy = sorted(ys)
            thr = sy[max(0, len(sy) // 4 - 1)] if len(sy) >= 4 else sy[0]
            p = predict(xs, hist, lo, hi)
            if p <= thr:
                flagged.append(n)
        y = row[yi]
        for j, v in enumerate(xs):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lo[j] = min(lo.get(j, v), v)
                hi[j] = max(hi.get(j, v), v)
        if y != "?" and isinstance(y, (int, float)):
            hist.append((xs, y))
            ys.append(y)
    return flagged, len(order)


def main():
    import json
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] or None
    flagged, n = run(path, only)
    print("Flagged %d of %d arriving configs as likely cheap (best quarter)." % (len(flagged), n))
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
