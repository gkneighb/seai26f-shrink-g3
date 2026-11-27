import sys, json
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def score(ys_in, ys_out, sd):
    n1, n2 = len(ys_in), len(ys_out)
    n = n1 + n2
    if n1 < max(3, 0.05 * n) or n2 < 3 or sd <= 0:
        return None
    d = (sum(ys_in) / n1 - sum(ys_out) / n2) / sd
    if d <= 0:
        return None
    return d * (n1 * n2) ** 0.5 / n


def candidates(vals):
    """vals: list of (x, y). Yields (descriptor, predicate)."""
    xs = sorted(set(x for x, _ in vals))
    if all(isnum(x) for x in xs):
        if len(xs) <= 8:
            for x in xs:
                yield {"value": x}, (lambda v, x=x: v == x)
        if len(xs) > 1:
            if len(xs) > 24:
                ths = sorted(set(xs[int(i * (len(xs) - 1) / 24)] for i in range(25)))
            else:
                ths = xs
            for t in ths:
                if t != xs[-1]:
                    yield {"lo": xs[0], "hi": t}, (lambda v, t=t: v <= t)
                if t != xs[0]:
                    yield {"lo": t, "hi": xs[-1]}, (lambda v, t=t: v >= t)
    else:
        for x in xs:
            yield {"value": x}, (lambda v, x=x: v == x)


def analyse(tbl, idx):
    y = tbl.cols.y[0]
    rows = [tbl.rows[i] for i in idx if 0 <= i < len(tbl.rows)
            and tbl.rows[i][y.at] != "?"]
    ys = [r[y.at] for r in rows]
    if len(ys) < 6:
        return [], ys
    mu = sum(ys) / len(ys)
    sd = (sum((v - mu) ** 2 for v in ys) / (len(ys) - 1)) ** 0.5
    found = []
    for c in tbl.cols.x:
        vals = [(r[c.at], r[y.at]) for r in rows if r[c.at] != "?"]
        if len(vals) < 6:
            continue
        best = None
        for desc, pred in candidates(vals):
            a = [yv for x, yv in vals if pred(x)]
            b = [yv for x, yv in vals if not pred(x)]
            s = score(a, b, sd)
            if s is not None and (best is None or s > best[0]):
                best = (s, desc, len(a), sum(a) / len(a), sum(b) / len(b))
        if best:
            found.append((best[0], c.name, best))
    found.sort(key=lambda p: -p[0])
    return found[:6], ys


def main():
    tbl = load(sys.argv[1])
    n = len(tbl.rows)
    idx = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else list(range(n))
    found, ys = analyse(tbl, idx)
    y = tbl.cols.y[0]
    print("Why are expensive runs expensive? Knob settings tied to higher %s" % y.name)
    if ys:
        s = sorted(ys)
        print("bill range %.4g..%.4g, median %.4g" % (s[0], s[-1], s[len(s) // 2]))
    factors = []
    for sc, name, b in found:
        _, desc, cnt, m_in, m_out = b
        if "value" in desc:
            what = "== %s" % desc["value"]
        else:
            what = "in [%s, %s]" % (desc["lo"], desc["hi"])
        print("%s %s: %d runs, mean bill %.4g vs %.4g otherwise (effect %.3f)"
              % (name, what, cnt, m_in, m_out, sc))
        f = {"column": name}
        f.update(desc)
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
