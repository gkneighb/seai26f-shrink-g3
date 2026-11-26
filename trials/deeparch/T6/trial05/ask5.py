import sys, json, math
from ezr import csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def candidates(vals):
    """Yield (kind, lo, hi, test) groups for a column's values."""
    ds = sorted(set(vals), key=lambda v: (str(type(v)), v))
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ds)
    out = []
    if len(ds) <= 12:
        for v in ds:
            out.append(("value", v, v))
    if numeric and len(ds) > 2:
        for k in range(len(ds) - 1):
            out.append(("range", ds[0], ds[k]))
            out.append(("range", ds[k + 1], ds[-1]))
    return out, numeric


def inside(kind, lo, hi, v):
    if kind == "value":
        return v == lo
    return lo <= v <= hi


def analyse(head, rows, goal):
    ys = [r[goal] for r in rows if r[goal] != "?"]
    n = len(ys)
    mu = sum(ys) / n
    sd = math.sqrt(sum((y - mu) ** 2 for y in ys) / max(1, n - 1)) + 1e-32
    res = []
    for c, name in enumerate(head):
        if c == goal or name.endswith("X"):
            continue
        pairs = [(r[c], r[goal]) for r in rows if r[c] != "?" and r[goal] != "?"]
        cands, numeric = candidates([p[0] for p in pairs])
        best = None
        for kind, lo, hi in cands:
            g = [y for v, y in pairs if inside(kind, lo, hi, v)]
            m = len(g)
            if m < max(3, 0.05 * n) or m > 0.9 * n:
                continue
            gm = sum(g) / m
            rest = [y for v, y in pairs if not inside(kind, lo, hi, v)]
            rm = sum(rest) / len(rest)
            score = (gm - rm) / sd * math.sqrt(m * len(rest) / (m + len(rest)))
            if gm > mu and (best is None or score > best[0]):
                best = (score, kind, lo, hi, m, gm, rm)
        if best:
            res.append((name,) + best)
    res.sort(key=lambda t: -t[1])
    return res, mu


def main(argv):
    head, rows = load(argv[0])
    if len(argv) > 1:
        rows = [rows[int(a)] for a in argv[1:] if 0 <= int(a) < len(rows)]
    goal = head.index("Aws-theano-")
    res, mu = analyse(head, rows, goal)
    print("Why runs are expensive (mean bill %.4g over %d runs). Knob settings tied to higher bills:"
          % (mu, len(rows)))
    factors = []
    for name, score, kind, lo, hi, m, gm, rm in res[:6]:
        if kind == "value":
            desc = "%s == %s" % (name, lo)
            factors.append({"column": name, "value": lo})
        else:
            desc = "%s in [%s, %s]" % (name, lo, hi)
            factors.append({"column": name, "lo": lo, "hi": hi})
        print("%s: n=%d, mean bill %.4g vs %.4g elsewhere (score %.2f)"
              % (desc, m, gm, rm, score))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1:])
