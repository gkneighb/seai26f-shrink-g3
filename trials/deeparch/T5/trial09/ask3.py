import sys
from ezr import csv, same, adds


def load(path, keep=None):
    rows = list(csv(path))
    header, data = rows[0], rows[1:]
    if keep is not None:
        data = [data[i] for i in keep if 0 <= i < len(data)]
    return header, data


def compare(a, b):
    a = sorted(v for v in a if isinstance(v, (int, float)))
    b = sorted(v for v in b if isinstance(v, (int, float)))
    if len(a) < 2 or len(b) < 2:
        return "SAME", a, b
    return ("SAME" if same(a, b) else "DIFFERENT"), a, b


def describe(name, xs):
    if not xs:
        return "%s: n=0" % name
    n = adds(xs)
    return "%s: n=%d mean=%.3f sd=%.3f median=%.3f" % (
        name, n.n, n.mu, n.div(), xs[len(xs) // 2])


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] or None
    header, data = load(path, keep)
    y = header.index("Aws-theano-")
    b = header.index("batch_size")
    one = [r[y] for r in data if r[b] == 1 and r[y] != "?"]
    other = [r[y] for r in data if r[b] != 1 and r[y] != "?"]
    named, s1, s2 = compare(one, other)
    print("Bill (Aws-theano-, lower is better): batch_size==1 vs others")
    print(describe("batch_size==1", s1))
    print(describe("batch_size!=1", s2))
    print("batch_size verdict:", named)
    coin = "SAME"
    if "coin" in header:
        c = header.index("coin")
        h = [r[y] for r in data if r[c] == "heads" and r[y] != "?"]
        t = [r[y] for r in data if r[c] == "tails" and r[y] != "?"]
        coin, s1, s2 = compare(h, t)
        print("Check: coin heads vs tails")
        print(describe("heads", s1))
        print(describe("tails", s2))
        print("coin verdict:", coin)
    import json
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
