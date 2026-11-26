import sys, json
from ezr import csv, Tbl, same


def compare(t, rows_a, rows_b):
    def ys(rows):
        out = []
        for r in rows:
            if any(r[c.at] == "?" for c in t.cols.y):
                continue
            out.append(t.disty(r))
        return sorted(out)
    a, b = ys(rows_a), ys(rows_b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", a, b
    return ("SAME" if same(a, b) else "DIFFERENT"), a, b


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def rate(t, rows, name):
    j = t.cols.names.index(name)
    v = [r[j] for r in rows if r[j] != "?"]
    return mean(v)


def report(t, label, na, nb, ra, rb, verdict, a, b):
    print("%s: %s n=%d vs %s n=%d" % (label, na, len(ra), nb, len(rb)))
    for g in ("Is_LM+", "Is_FE+"):
        print("  %s mean: %.3f vs %.3f" % (g, rate(t, ra, g), rate(t, rb, g)))
    print("  distance-to-heaven mean (lower = smellier): %.3f vs %.3f"
          % (mean(a), mean(b)))
    print("  verdict:", verdict)


def main(path):
    t = Tbl(csv(path))
    names = t.cols.names
    loc = names.index("LOC_method")
    big = [r for r in t.rows if r[loc] != "?" and r[loc] > 50]
    small = [r for r in t.rows if r[loc] != "?" and r[loc] <= 50]
    v1, a, b = compare(t, big, small)
    report(t, "LOC_method > 50 vs <= 50", ">50", "<=50", big, small, v1, a, b)
    v2 = "SAME"
    if "coin" in names:
        ci = names.index("coin")
        h = [r for r in t.rows if r[ci] == "heads"]
        tl = [r for r in t.rows if r[ci] == "tails"]
        v2, a, b = compare(t, h, tl)
        report(t, "coin check", "heads", "tails", h, tl, v2, a, b)
    print("RESULT " + json.dumps({"named": v1, "coin": v2}))


if __name__ == "__main__":
    main(sys.argv[1])
