import sys
from ezr import csv, same, cohen, cliffs, ks


def load(path, picks=None):
    rows = list(csv(path))
    head, data = rows[0], rows[1:]
    if picks:
        data = [data[i] for i in picks if 0 <= i < len(data)]
    return head, data


def compare(name, a, b):
    a = sorted(a)
    b = sorted(b)
    if len(a) < 2 or len(b) < 2:
        print("%s: not enough rows (%d vs %d) -> SAME" % (name, len(a), len(b)))
        return "SAME"
    med = lambda t: t[len(t) // 2]
    verdict = "SAME" if same(a, b) else "DIFFERENT"
    print("%s: n=%d median=%.4g | n=%d median=%.4g | cohen=%.3f cliffs=%.3f ks=%.3f -> %s"
          % (name, len(a), med(a), len(b), med(b),
             cohen(a, b), cliffs(a, b), ks(a, b), verdict))
    return verdict


def split(head, data, col, test):
    gi = head.index("Aws-theano-")
    ci = head.index(col)
    ya, yb = [], []
    for r in data:
        y = r[gi]
        if y == "?" or r[ci] == "?":
            continue
        (ya if test(r[ci]) else yb).append(y)
    return ya, yb


def main(argv):
    picks = [int(x) for x in argv[2:]] if len(argv) > 2 else None
    head, data = load(argv[1], picks)
    print("Does batch_size drive the bill (Aws-theano-, lower is better)?")
    a, b = split(head, data, "batch_size", lambda v: v == 1)
    named = compare("batch_size==1 vs others", a, b)
    coin = "SAME"
    if "coin" in head:
        a, b = split(head, data, "coin", lambda v: v == "heads")
        coin = compare("coin heads vs tails", a, b)
    if named == "DIFFERENT":
        print("Answer: the data agrees; batch size 1 rows differ in bill.")
    else:
        print("Answer: the data does not show a real batch size effect.")
    import json
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv)
