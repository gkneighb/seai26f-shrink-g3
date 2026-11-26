import sys, json
from ezr import csv, same, cohen, cliffs, ks, thing


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def split(header, rows, col, a, b):
    i = header.index(col)
    y = header.index("Aws-theano-")
    xs = sorted(r[y] for r in rows if r[i] == a and r[y] != "?")
    ys = sorted(r[y] for r in rows if r[i] == b and r[y] != "?")
    return xs, ys


def compare(xs, ys):
    if len(xs) < 2 or len(ys) < 2:
        return "SAME", None
    s = same(xs, ys)
    return ("SAME" if s else "DIFFERENT"), (cohen(xs, ys), cliffs(xs, ys), ks(xs, ys))


def main(path):
    header, rows = load(path)
    bi = header.index("batch_size")
    y = header.index("Aws-theano-")
    xs = sorted(r[y] for r in rows if r[bi] == 1 and r[y] != "?")
    ys = sorted(r[y] for r in rows if r[bi] != 1 and r[y] != "?")
    named, st = compare(xs, ys)
    print("batch_size==1: n=%d median=%s" % (len(xs), xs[len(xs)//2] if xs else None))
    print("batch_size!=1: n=%d median=%s" % (len(ys), ys[len(ys)//2] if ys else None))
    if st:
        print("cohen=%.3f cliffs=%.3f ks=%.3f" % st)
    print("batch size vs bill:", named)
    coin = "SAME"
    if "coin" in header:
        cx, cy = split(header, rows, "coin", "heads", "tails")
        coin, st2 = compare(cx, cy)
        print("coin heads n=%d tails n=%d" % (len(cx), len(cy)))
        if st2:
            print("cohen=%.3f cliffs=%.3f ks=%.3f" % st2)
        print("coin check:", coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1])
