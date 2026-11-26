import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks, adds


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def load(file):
    return Tbl(csv(file))


def groups(t, rows, pred):
    y = t.cols.y[0]
    a, b = [], []
    for r in rows:
        v = r[y.at]
        if not isnum(v):
            continue
        (a if pred(r) else b).append(v)
    return sorted(a), sorted(b)


def compare(xs, ys):
    if len(xs) < 2 or len(ys) < 2:
        return "SAME", None
    verdict = "SAME" if same(xs, ys) else "DIFFERENT"
    return verdict, (cohen(xs, ys), cliffs(xs, ys), ks(xs, ys))


def med(v):
    return v[len(v) // 2] if v else float("nan")


def report(label, na, nb, xs, ys, verdict, stats):
    print("%s: group A n=%d median bill=%.4g; group B n=%d median bill=%.4g"
          % (label, len(xs), med(xs), len(ys), med(ys)))
    if stats:
        print("  cohen=%.3f cliffs=%.3f ks=%.3f -> %s"
              % (stats + (verdict,)))
    else:
        print("  too few rows to test -> %s" % verdict)


def main(argv):
    t = load(argv[0])
    names = t.cols.names
    rows = t.rows
    bi = names.index("batch_size")
    xs, ys = groups(t, rows, lambda r: r[bi] == 1)
    named, st = compare(xs, ys)
    print("Batch size 1 (A) vs all other batch sizes (B):")
    report("batch_size", len(xs), len(ys), xs, ys, named, st)
    coin = "SAME"
    if "coin" in names:
        ci = names.index("coin")
        cx, cy = groups(t, rows, lambda r: r[ci] == "heads")
        coin, st2 = compare(cx, cy)
        print("Check: coin heads (A) vs tails (B):")
        report("coin", len(cx), len(cy), cx, cy, coin, st2)
    if named == "DIFFERENT":
        print("The data agrees: batch size 1 rows have a different bill.")
    else:
        print("The data does not show a real difference for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1:])
