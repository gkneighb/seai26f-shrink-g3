import sys, json
from ezr import csv, same, adds


def split(rows, names, col, test):
    at = names.index(col)
    y = names.index("Aws-theano-")
    a, b = [], []
    for r in rows:
        v = r[y]
        if v == "?" or not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        (a if test(r[at]) else b).append(v)
    return sorted(a), sorted(b)


def verdict(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def describe(label, a, b, v):
    ma = adds(a).mid() if a else float("nan")
    mb = adds(b).mid() if b else float("nan")
    print("%s: group A n=%d mean bill=%.4g | group B n=%d mean bill=%.4g -> %s"
          % (label, len(a), ma, len(b), mb, v))


def main(path, picks):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    out = {}
    a, b = split(rows, names, "batch_size", lambda v: v == 1)
    out["named"] = verdict(a, b)
    describe("batch_size==1 vs others", a, b, out["named"])
    if "coin" in names:
        a, b = split(rows, names, "coin", lambda v: v == "heads")
        out["coin"] = verdict(a, b)
        describe("coin heads vs tails", a, b, out["coin"])
    else:
        out["coin"] = "SAME"
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
