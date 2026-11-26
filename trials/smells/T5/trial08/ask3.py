import sys, json
from ezr import csv, same


def load(path, keep=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if keep is not None:
        body = [body[i] for i in keep if 0 <= i < len(body)]
    return head, body


def score(head, r):
    vals = []
    for g in ("Is_LM+", "Is_FE+"):
        v = r[head.index(g)]
        if isinstance(v, bool):
            v = int(v)
        if not isinstance(v, (int, float)):
            return None
        vals.append(v)
    return sum(vals)


def compare(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(sorted(a), sorted(b)) else "DIFFERENT"


def rate(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    keep = [int(x) for x in sys.argv[2:]] or None
    head, body = load(sys.argv[1], keep)
    loc = head.index("LOC_method")
    big, small, heads, tails = [], [], [], []
    ci = head.index("coin") if "coin" in head else None
    for r in body:
        s = score(head, r)
        if s is None:
            continue
        l = r[loc]
        if isinstance(l, (int, float)) and not isinstance(l, bool):
            (big if l > 50 else small).append(s)
        if ci is not None:
            if r[ci] == "heads":
                heads.append(s)
            elif r[ci] == "tails":
                tails.append(s)
    named = compare(big, small)
    coin = compare(heads, tails) if ci is not None else "SAME"
    print("LOC>50: n=%d mean smell score (LM+ + FE+) = %.3f" % (len(big), rate(big)))
    print("LOC<=50: n=%d mean smell score = %.3f" % (len(small), rate(small)))
    print("Long vs short methods: %s" % named)
    print("Coin check heads n=%d (%.3f) vs tails n=%d (%.3f): %s"
          % (len(heads), rate(heads), len(tails), rate(tails), coin))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
