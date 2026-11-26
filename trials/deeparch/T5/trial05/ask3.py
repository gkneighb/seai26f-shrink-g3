import sys, json
from ezr import csv, same, adds


def load(path, keep=None):
    it = csv(path)
    header = next(it)
    rows = list(it)
    if keep is not None:
        rows = [rows[i] for i in keep if 0 <= i < len(rows)]
    return header, rows


def compare(header, rows, col, pred, goal):
    ci, gi = header.index(col), header.index(goal)
    a, b = [], []
    for r in rows:
        if len(r) <= max(ci, gi) or r[gi] == "?" or r[ci] == "?":
            continue
        (a if pred(r[ci]) else b).append(r[gi])
    if len(a) < 2 or len(b) < 2:
        return "SAME", a, b
    a.sort(); b.sort()
    return ("SAME" if same(a, b) else "DIFFERENT"), a, b


def describe(label, a, b, verdict):
    def s(x):
        if not x:
            return "n=0"
        n = adds(x)
        return "n=%d mean=%.4g median=%.4g sd=%.4g" % (n.n, n.mu, x[len(x)//2], n.div())
    print(label)
    print("  group A: " + s(a))
    print("  group B: " + s(b))
    print("  verdict: " + verdict)


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] or None
    header, rows = load(path, keep)
    goal = "Aws-theano-"
    v1, a, b = compare(header, rows, "batch_size", lambda x: x == 1, goal)
    describe("batch_size == 1 vs others (bill, lower is better)", a, b, v1)
    v2 = "SAME"
    if "coin" in header:
        v2, a2, b2 = compare(header, rows, "coin", lambda x: x == "heads", goal)
        describe("coin heads vs tails (check)", a2, b2, v2)
    if v1 == "DIFFERENT":
        print("The data says batch size 1 does change the bill.")
    else:
        print("The data does not show batch size 1 changing the bill.")
    print("RESULT " + json.dumps({"named": v1, "coin": v2}))


if __name__ == "__main__":
    main()
