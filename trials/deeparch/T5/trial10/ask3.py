import sys, json
from ezr import csv, same, cohen, cliffs, ks, adds


def load(path, keep=None):
    it = csv(path)
    header = [str(h) for h in next(it)]
    rows = list(it)
    if keep is not None:
        rows = [rows[i] for i in keep if 0 <= i < len(rows)]
    return header, rows


def compare(rows, gi, yi, pred):
    a, b = [], []
    for r in rows:
        if len(r) <= max(gi, yi):
            continue
        y = r[yi]
        if y == "?" or not isinstance(y, (int, float)) or isinstance(y, bool):
            continue
        if r[gi] == "?":
            continue
        (a if pred(r[gi]) else b).append(y)
    return sorted(a), sorted(b)


def verdict(name, a, b):
    if len(a) < 2 or len(b) < 2:
        print("%s: not enough data (%d vs %d)" % (name, len(a), len(b)))
        return "SAME"
    s = same(a, b)
    ma, mb = adds(a).mid(), adds(b).mid()
    print("%s: n=%d vs %d, mean bill %.4g vs %.4g, cohen=%.3f cliffs=%.3f ks=%.3f -> %s"
          % (name, len(a), len(b), ma, mb, cohen(a, b), cliffs(a, b), ks(a, b),
             "SAME" if s else "DIFFERENT"))
    return "SAME" if s else "DIFFERENT"


def main(argv):
    keep = [int(x) for x in argv[2:]] if len(argv) > 2 else None
    header, rows = load(argv[1], keep)
    yi = header.index("Aws-theano-")
    out = {"named": "SAME", "coin": "SAME"}
    if "batch_size" in header:
        gi = header.index("batch_size")
        a, b = compare(rows, gi, yi, lambda v: v == 1)
        out["named"] = verdict("batch_size==1 vs others", a, b)
    if "coin" in header:
        gi = header.index("coin")
        a, b = compare(rows, gi, yi, lambda v: v == "heads")
        out["coin"] = verdict("coin heads vs tails", a, b)
    if out["named"] == "DIFFERENT":
        print("The data agrees: batch size 1 rows have a different bill.")
    else:
        print("The data does not show batch size 1 changing the bill beyond noise.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv)
