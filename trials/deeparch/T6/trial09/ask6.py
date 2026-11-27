import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def stats(vals):
    n = len(vals)
    mu = sum(vals) / n
    sd = sqrt(sum((v - mu) ** 2 for v in vals) / max(1, n - 1)) or 1.0
    return mu, sd


def contributions(t, better, worse):
    y = t.cols.y[0].at
    known = [r for r in t.rows if r[y] != "?"]
    ys = [r[y] for r in known]
    out = []
    if len(ys) < 2:
        return out
    ymu, ysd = stats(ys)
    for c in t.cols.x:
        xb, xw = better[c.at], worse[c.at]
        if xb == xw or xb == "?" or xw == "?":
            continue
        pairs = [(r[c.at], r[y]) for r in known if r[c.at] != "?"]
        if len(pairs) < 2:
            continue
        if isinstance(c, Num):
            xs = [p[0] for p in pairs]
            xmu, xsd = stats(xs)
            cov = sum((p[0] - xmu) * (p[1] - ymu) for p in pairs) / max(1, len(pairs) - 1)
            corr = cov / (xsd * ysd)
            score = (xw - xb) / xsd * corr
        else:
            def m(v):
                s = [b for a, b in pairs if a == v]
                return sum(s) / len(s) if s else ymu
            score = (m(xw) - m(xb)) / ysd
        out.append((score, c.name))
    out.sort(key=lambda z: -z[0])
    return out


def main(path, picks=None):
    t = Tbl(csv(path))
    a, b = int(picks[0]), int(picks[1])
    y = t.cols.y[0].at
    ra, rb = t.rows[a], t.rows[b]
    ba = ra[y] if ra[y] != "?" else float("inf")
    bb = rb[y] if rb[y] != "?" else float("inf")
    if ba <= bb:
        pick, better, worse, other = "a", ra, rb, "b"
    else:
        pick, better, worse, other = "b", rb, ra, "a"
    names = t.cols.names
    sc = contributions(t, better, worse)
    good = [s for s in sc if s[0] > 0][:3]
    if not good:
        good = sc[:3]
    print("Launch config (row %d) rather than row %d." %
          (a if pick == "a" else b, b if pick == "a" else a))
    print("Training bill: row %d = %s, row %d = %s (lower is better)." %
          (a, ra[y], b, rb[y]))
    reasons = []
    for s, name in good:
        k = names.index(name)
        va, vb = ra[k], rb[k]
        reasons.append({"column": name, "a": va, "b": vb})
        print("  %s: a=%s, b=%s (across all past runs, the %s value goes with cheaper bills; score %.2f)"
              % (name, va, vb, "row " + (str(a) if pick == "a" else str(b)), s))
    print("RESULT " + json.dumps({"better": pick, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
