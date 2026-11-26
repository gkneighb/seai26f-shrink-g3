import sys, csv as _csv
from ezr import same, cohen, cliffs, ks


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        r = list(_csv.reader(f))
    header = [h.strip() for h in r[0]]
    rows = [x for x in r[1:] if x and any(c.strip() for c in x)]
    return header, rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def compare(a, b):
    a = sorted(a)
    b = sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    res = same(a, b)
    stats = (cohen(a, b), cliffs(a, b), ks(a, b))
    return ("SAME" if res else "DIFFERENT"), stats


def main(path):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    bi = header.index("batch_size")
    out = {}

    one, other = [], []
    for r in rows:
        y = num(r[gi])
        b = num(r[bi])
        if y is None or b is None:
            continue
        (one if b == 1 else other).append(y)
    v, st = compare(one, other)
    out["named"] = v
    print("batch_size==1: n=%d, others: n=%d" % (len(one), len(other)))
    if one and other:
        print("median bill: %.4g vs %.4g" % (sorted(one)[len(one)//2], sorted(other)[len(other)//2]))
    if st:
        print("cohen=%.3f cliffs=%.3f ks=%.3f" % st)
    print("batch_size effect:", v)

    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r in rows:
            y = num(r[gi])
            if y is None:
                continue
            c = r[ci].strip()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)
        v2, st2 = compare(h, t)
        print("coin heads n=%d tails n=%d" % (len(h), len(t)))
        if st2:
            print("cohen=%.3f cliffs=%.3f ks=%.3f" % st2)
        print("coin effect:", v2)
        out["coin"] = v2
    else:
        out["coin"] = "SAME"

    import json
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
