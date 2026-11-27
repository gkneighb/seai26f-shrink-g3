import sys
from ezr import csv, same, adds


def load(path, keep=None):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    if keep is not None:
        data = [data[i] for i in keep if 0 <= i < len(data)]
    return names, data


def groups(names, data, col, pred):
    gi = names.index("Aws-theano-")
    ci = names.index(col)
    a, b = [], []
    for r in data:
        y = r[gi]
        if y == "?" or r[ci] == "?":
            continue
        (a if pred(r[ci]) else b).append(y)
    return sorted(a), sorted(b)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def describe(label, a, b):
    for nm, g in (("group A", a), ("group B", b)):
        s = adds(g)
        print("  %s %s: n=%d mean=%.4g sd=%.4g" % (label, nm, s.n, s.mu, s.div()))


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] or None
    names, data = load(path, keep)
    out = {}

    a, b = groups(names, data, "batch_size", lambda v: v == 1)
    print("Bill (Aws-theano-) for batch_size==1 (A) vs other rows (B):")
    describe("batch", a, b)
    out["named"] = verdict(a, b)
    print("  verdict:", out["named"])

    if "coin" in names:
        a, b = groups(names, data, "coin", lambda v: v == "heads")
        print("Check: coin heads (A) vs tails (B):")
        describe("coin", a, b)
        out["coin"] = verdict(a, b)
    else:
        out["coin"] = "SAME"
    print("  verdict:", out["coin"])

    import json
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
