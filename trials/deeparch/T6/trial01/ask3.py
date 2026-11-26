import sys, json
from ezr import Tbl, csv, same, cohen, cliffs, ks, adds


def split(t, name, pred):
    names = t.cols.names
    at = names.index(name)
    y = t.cols.y[0].at
    a, b = [], []
    for r in t.rows:
        if r[y] == "?" or r[at] == "?":
            continue
        (a if pred(r[at]) else b).append(r[y])
    return sorted(a), sorted(b)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    return ("SAME" if same(a, b) else "DIFFERENT"), (cohen(a, b), cliffs(a, b), ks(a, b))


def report(label, a, b, v, stats):
    print("%s: n=%d vs n=%d" % (label, len(a), len(b)))
    if a and b:
        print("  mean bill: %.4g vs %.4g" % (adds(a).mu, adds(b).mu))
        print("  median bill: %.4g vs %.4g" % (a[len(a) // 2], b[len(b) // 2]))
    if stats:
        print("  cohen=%.3f cliffs=%.3f ks=%.3f" % stats)
    print("  verdict:", v)


def main(path, extra):
    t = Tbl(csv(path))
    a, b = split(t, "batch_size", lambda x: x == 1)
    v1, s1 = verdict(a, b)
    report("batch_size==1 vs others", a, b, v1, s1)
    if "coin" in t.cols.names:
        c, d = split(t, "coin", lambda x: x == "heads")
        v2, s2 = verdict(c, d)
        report("coin heads vs tails", c, d, v2, s2)
    else:
        v2 = "SAME"
    print("Answer: batch size 1 vs others is %s" % v1)
    print("RESULT " + json.dumps({"named": v1, "coin": v2}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
