import sys, json
from ezr import csv, same, cohen, cliffs, ks


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(a, b):
    a, b = sorted(a), sorted(b)
    if len(a) < 2 or len(b) < 2:
        return "SAME", None
    ok = same(a, b)
    return ("SAME" if ok else "DIFFERENT"), (cohen(a, b), cliffs(a, b), ks(a, b))


def main(path):
    rows = list(csv(path))
    head, body = rows[0], rows[1:]
    ix = {h: i for i, h in enumerate(head)}
    r = ix["RISKS-"]
    s = ix["SCED"]
    sv = [row[s] for row in body if num(row[s])]
    med = median(sv)
    hi, lo = [], []
    for row in body:
        if not num(row[s]) or not num(row[r]):
            continue
        (hi if row[s] > med else lo).append(row[r])
    named, st = compare(hi, lo)
    print("SCED median:", med)
    print("Relaxed (SCED > median): n=%d median risk=%s" % (len(hi), median(hi)))
    print("Others: n=%d median risk=%s" % (len(lo), median(lo)))
    if st:
        print("cohen=%.3f cliffs=%.3f ks=%.3f" % st)
    print("Relaxed schedule vs risk:", named)
    coin = "SAME"
    if "coin" in ix:
        c = ix["coin"]
        h = [row[r] for row in body if row[c] == "heads" and num(row[r])]
        t = [row[r] for row in body if row[c] == "tails" and num(row[r])]
        coin, cs = compare(h, t)
        print("Coin check: heads n=%d, tails n=%d ->" % (len(h), len(t)), coin)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main(sys.argv[1])
