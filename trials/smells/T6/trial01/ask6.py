import sys, json
from ezr import csv, thing


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def fnum(s):
    v = thing(s) if isinstance(s, str) else s
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def score(raw, names, cols):
    return sum((fnum(raw[i]) or 0.0) for i in cols if i < len(raw))


def explain(path, a, b):
    rows = raw_rows(path)
    names, data = rows[0], rows[1:]
    gi = [i for i, n in enumerate(names) if n.endswith("+")]
    xi = [i for i, n in enumerate(names) if not n.endswith(("+", "-", "X"))]
    size = [names.index(n) for n in ("LOC_method", "CYCLO_method", "ATFD_method")
            if n in names]
    ra = data[a] + ["?"] * (len(names) - len(data[a]))
    rb = data[b] + ["?"] * (len(names) - len(data[b]))
    sa, sb = score(ra, names, gi), score(rb, names, gi)
    za, zb = score(ra, names, size), score(rb, names, size)
    if (sa, za) >= (sb, zb):
        better = "a"
    else:
        better = "b"

    cand = []
    for i in xi:
        va, vb = fnum(ra[i]), fnum(rb[i])
        if va is None or vb is None or va == vb:
            if va is None and vb is None and ra[i] != rb[i] and ra[i] != "?" and rb[i] != "?":
                cand.append((0.5, i))
            continue
        vals = [fnum(r[i]) for r in data if i < len(r)]
        vals = [v for v in vals if v is not None]
        if len(vals) > 1:
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        else:
            sd = 0.0
        cand.append((abs(va - vb) / (sd + 1e-9), i))
    cand.sort(key=lambda t: -t[0])
    reasons = [{"column": names[i], "a": ra[i], "b": rb[i]} for _, i in cand[:5]]
    return better, sa, sb, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, sa, sb, reasons = explain(path, a, b)
    print("Row %d: smells (LM+ and FE+ summed) = %d; row %d: smells = %d" % (a, sa, b, sb))
    print("Row %s is the smellier method (higher is better for the client)." % (
        a if better == "a" else b))
    print("Biggest differences in the metrics (a=row %d, b=row %d):" % (a, b))
    for r in reasons:
        print("  %s: a=%s, b=%s" % (r["column"], r["a"], r["b"]))
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
