import sys
from ezr import csv, same, cohen, cliffs, ks


def load(path, picks=None):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    if picks:
        body = [body[i] for i in picks if 0 <= i < len(body)]
    return head, body


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    ok = same(a, b)
    return ("SAME" if ok else "DIFFERENT"), (cohen(a, b), cliffs(a, b), ks(a, b))


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def main(path, picks):
    head, body = load(path, picks)
    ri = head.index("RISKS-")
    si = head.index("SCED")
    ok = [r for r in body if isinstance(r[ri], (int, float))
          and isinstance(r[si], (int, float))]
    med = median([r[si] for r in ok])
    hi = [r[ri] for r in ok if r[si] > med]
    lo = [r[ri] for r in ok if r[si] <= med]
    named, st = compare(hi, lo)
    mh = sum(hi) / len(hi) if hi else float("nan")
    ml = sum(lo) / len(lo) if lo else float("nan")
    print("SCED median = %s" % med)
    print("RISKS- mean, relaxed (SCED > median): %.3f (n=%d)" % (mh, len(hi)))
    print("RISKS- mean, others: %.3f (n=%d)" % (ml, len(lo)))
    if st:
        print("cohen=%.3f cliffs=%.3f ks=%.3f" % st)
    if named == "SAME":
        print("Relaxed-schedule plans do not differ in risk from the rest: folklore.")
    else:
        print("Relaxed-schedule plans really differ in risk (%s)." %
              ("lower" if mh < ml else "higher"))
    coin = "SAME"
    if "coin" in head:
        ci = head.index("coin")
        h = [r[ri] for r in body if r[ci] == "heads"
             and isinstance(r[ri], (int, float))]
        t = [r[ri] for r in body if r[ci] == "tails"
             and isinstance(r[ri], (int, float))]
        coin, _ = compare(h, t)
        print("Coin check (heads vs tails): %s" % coin)
    import json
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    picks = [int(x) for x in sys.argv[2:]] or None
    main(sys.argv[1], picks)
