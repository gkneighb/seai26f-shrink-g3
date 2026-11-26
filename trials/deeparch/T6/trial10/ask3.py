import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks


def split(rows, ci, gi, pred):
    a, b = [], []
    for r in rows:
        y = r[gi]
        if not isinstance(y, (int, float)) or isinstance(y, bool):
            continue
        (a if pred(r[ci]) else b).append(y)
    return sorted(a), sorted(b)


def verdict(a, b, label):
    if len(a) < 2 or len(b) < 2:
        print(label, ": not enough rows in a group (%d vs %d) -> SAME" % (len(a), len(b)))
        return "SAME"
    med = lambda t: t[len(t) // 2]
    s = same(a, b)
    print("%s: n=%d vs %d, median bill %.4g vs %.4g, cohen=%.3f cliffs=%.3f ks=%.3f -> %s" % (
        label, len(a), len(b), med(a), med(b), cohen(a, b), cliffs(a, b), ks(a, b),
        "SAME" if s else "DIFFERENT"))
    return "SAME" if s else "DIFFERENT"


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    gi = names.index("Aws-theano-")
    rows = t.rows
    out = {}
    bi = names.index("batch_size")
    a, b = split(rows, bi, gi, lambda v: v == 1)
    out["named"] = verdict(a, b, "batch_size==1 vs others")
    if "coin" in names:
        ci = names.index("coin")
        a, b = split(rows, ci, gi, lambda v: v == "heads")
        out["coin"] = verdict(a, b, "coin heads vs tails")
    else:
        out["coin"] = "SAME"
    if out["named"] == "DIFFERENT":
        print("The data agrees: batch size 1 rows have a different bill than the rest.")
    else:
        print("The data does not show a real batch size 1 effect on the bill.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
