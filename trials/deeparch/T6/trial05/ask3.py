import sys, json
from ezr import csv, same, cohen, cliffs, ks


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    ok = same(a, b)
    stats = (cohen(a, b), cliffs(a, b), ks(a, b))
    return ("SAME" if ok else "DIFFERENT"), stats


def split(rows, col, goal, pred):
    g1, g2 = [], []
    for r in rows:
        y = r[goal]
        if y == "?" or r[col] == "?":
            continue
        (g1 if pred(r[col]) else g2).append(y)
    return g1, g2


def describe(label, g1, g2, verdict, stats):
    def med(g):
        s = sorted(g)
        return s[len(s) // 2] if s else float("nan")
    print("%s: n=%d vs n=%d, medians %.4g vs %.4g -> %s" % (
        label, len(g1), len(g2), med(g1), med(g2), verdict))
    if stats:
        print("   cohen=%.3f cliffs=%.3f ks=%.3f" % stats)


def main(argv):
    head, rows = load(argv[0])
    if len(argv) > 1:
        idx = [int(a) for a in argv[1:] if 0 <= int(a) < len(rows)]
        rows = [rows[i] for i in idx]
    goal = head.index("Aws-theano-")
    out = {}

    bs = head.index("batch_size")
    g1, g2 = split(rows, bs, goal, lambda v: v == 1)
    v, st = compare(g1, g2)
    describe("batch_size==1 vs others (bill)", g1, g2, v, st)
    out["named"] = v

    if "coin" in head:
        c = head.index("coin")
        g1, g2 = split(rows, c, goal, lambda v: v == "heads")
        v, st = compare(g1, g2)
        describe("coin heads vs tails (bill)", g1, g2, v, st)
        out["coin"] = v
    else:
        out["coin"] = "SAME"

    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
