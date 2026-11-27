import sys, json
from ezr import csv, same, adds


def load(path, picks=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if picks:
        body = [body[i] for i in picks if 0 <= i < len(body)]
    return head, body


def col(head, name):
    return head.index(name)


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME"
    return "SAME" if same(a, b) else "DIFFERENT"


def describe(label, a, b, verdict):
    ma = adds(a).mid() if a else float("nan")
    mb = adds(b).mid() if b else float("nan")
    print("%s: n=%d mean risk=%.3f vs n=%d mean risk=%.3f -> %s"
          % (label, len(a), ma, len(b), mb, verdict))


def main():
    path = sys.argv[1]
    picks = [int(x) for x in sys.argv[2:]] or None
    head, body = load(path, picks)
    r = col(head, "RISKS-")
    s = col(head, "SCED")
    ok = [x for x in body if x[r] != "?" and x[s] != "?"]
    vals = sorted(x[s] for x in ok)
    med = vals[len(vals) // 2]
    hi = [x[r] for x in ok if x[s] > med]
    lo = [x[r] for x in ok if not x[s] > med]
    named = compare(hi, lo)
    describe("SCED > median (%s) vs rest" % med, hi, lo, named)

    coin = "SAME"
    if "coin" in head:
        c = col(head, "coin")
        h = [x[r] for x in body if x[r] != "?" and x[c] == "heads"]
        t = [x[r] for x in body if x[r] != "?" and x[c] == "tails"]
        coin = compare(h, t)
        describe("coin heads vs tails", h, t, coin)

    if named == "SAME":
        print("A relaxed schedule shows no real difference in risk; the gap is noise.")
    else:
        print("Risk really differs between the relaxed and tighter schedule groups.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
