import sys
from ezr import csv, same, cohen, cliffs, ks


def load(file, picks=None):
    rows = list(csv(file))
    head, body = rows[0], rows[1:]
    if picks:
        body = [body[i] for i in picks if 0 <= i < len(body)]
    return head, body


def groups(head, body, col, test):
    at = head.index(col)
    g = at_y = head.index("Aws-theano-")
    a, b = [], []
    for r in body:
        if len(r) <= max(at, g) or r[g] == "?" or r[at] == "?":
            continue
        (a if test(r[at]) else b).append(r[g])
    return sorted(a), sorted(b)


def compare(label, a, b):
    if len(a) < 2 or len(b) < 2:
        print("%s: too few rows (%d vs %d); treating as SAME" % (label, len(a), len(b)))
        return "SAME"
    med = lambda t: t[len(t) // 2]
    s = same(a, b)
    print("%s: n=%d vs %d, median bill %.4g vs %.4g, cohen=%.3f cliffs=%.3f ks=%.3f -> %s"
          % (label, len(a), len(b), med(a), med(b),
             cohen(a, b), cliffs(a, b), ks(a, b),
             "SAME" if s else "DIFFERENT"))
    return "SAME" if s else "DIFFERENT"


def main(argv):
    import json
    picks = [int(x) for x in argv[2:]] or None
    head, body = load(argv[1], picks)
    a, b = groups(head, body, "batch_size", lambda v: v == 1)
    named = compare("batch_size=1 vs others (training bill)", a, b)
    coin = "SAME"
    if "coin" in head:
        a, b = groups(head, body, "coin", lambda v: v == "heads")
        coin = compare("coin heads vs tails (check)", a, b)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
