import sys, json
from ezr import Tbl, Num, csv


def prep(t):
    """Normalise every x cell once (Num -> 0..1, Sym stays); '?' stays '?'."""
    out = []
    for r in t.rows:
        out.append([c.norm(r[c.at]) if isinstance(c, Num) else r[c.at]
                    for c in t.cols.x])
    return out


def gap(c, a, b):
    if a == "?" or b == "?":
        return 1.0 if a == b else 0.5
    if isinstance(c, Num):
        return abs(a - b)
    return 0.0 if a == b else 1.0


def dist(cols, a, b):
    s = 0.0
    for k, c in enumerate(cols):
        g = gap(c, a[k], b[k])
        s += g * g
    return (s / max(1, len(cols))) ** 0.5


def main(file, picks=None):
    t = Tbl(csv(file))
    n = len(t.rows)
    cols = t.cols.x
    P = prep(t)
    step = max(1, n // 200)
    ref = list(range(0, n, step))
    score = []
    for i in range(n):
        ds = [dist(cols, P[i], P[j]) for j in ref if j != i]
        score.append(sum(ds) / len(ds) if ds else 0.0)
    cand = range(n)
    if picks:
        cand = [i for i in picks if 0 <= i < n]
    order = sorted(cand, key=lambda i: (-score[i], i))[:5]
    print("Strangest methods (mean distance to the rest of the codebase, "
          "from code metrics only; goals ignored):")
    names = t.cols.names
    loc = names.index("LOC_method") if "LOC_method" in names else None
    for i in order:
        extra = ""
        if loc is not None:
            extra = ", LOC %s" % t.rows[i][loc]
        print("row %d: strangeness %.3f%s" % (i, score[i], extra))
    print("Mean strangeness over all methods: %.3f" % (sum(score) / max(1, n)))
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    args = sys.argv[1:]
    picks = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], picks)
