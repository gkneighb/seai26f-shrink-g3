import csv
import sys
import math
import random
import json

GOAL = "Aws-theano-"


def to_float(s):
    try:
        s = s.strip()
        if s == "" or s == "?":
            return None
        return float(s)
    except Exception:
        return None


def load(path, rows_sel):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if rows_sel:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return rows


def mwu_p(a, b):
    n1, n2 = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    tie = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (v, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1))) if n > 1 else 0
    if var <= 0:
        return 1.0
    z = (u - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def perm_p(a, b, iters=5000, seed=1):
    rnd = random.Random(seed)
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    allv = a + b
    n1 = len(a)
    tot = sum(allv)
    n2 = len(b)
    cnt = 0
    for _ in range(iters):
        rnd.shuffle(allv)
        s = sum(allv[:n1])
        d = abs(s / n1 - (tot - s) / n2)
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME", None, None
    p1 = mwu_p(a, b)
    p2 = perm_p(list(a), list(b))
    verdict = "DIFFERENT" if (p1 < 0.05 and p2 < 0.05) else "SAME"
    return verdict, p1, p2


def split(rows, keyf):
    a, b = [], []
    for r in rows:
        y = to_float(r.get(GOAL, "?") or "?")
        if y is None:
            continue
        g = keyf(r)
        if g is None:
            continue
        (a if g else b).append(y)
    return a, b


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]]
    rows = load(path, sel)

    def bs(r):
        v = to_float(r.get("batch_size", "?") or "?")
        if v is None:
            return None
        return v == 1

    a, b = split(rows, bs)
    v1, p1, p2 = compare(a, b)
    print("Bill (%s) for batch_size=1: n=%d mean=%.4f; other: n=%d mean=%.4f"
          % (GOAL, len(a), mean(a), len(b), mean(b)))
    if p1 is not None:
        print("Mann-Whitney p=%.4g, permutation p=%.4g" % (p1, p2))
    if v1 == "DIFFERENT":
        print("The data agree: batch size 1 rows have a different bill.")
    else:
        print("The data do not show a real difference in bill for batch size 1.")

    coin_v = "SAME"
    if rows and "coin" in rows[0]:
        def cf(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        ca, cb = split(rows, cf)
        coin_v, q1, q2 = compare(ca, cb)
        print("Check coin: heads n=%d mean=%.4f; tails n=%d mean=%.4f -> %s"
              % (len(ca), mean(ca), len(cb), mean(cb), coin_v))
    print("RESULT " + json.dumps({"named": v1, "coin": coin_v}))


if __name__ == "__main__":
    main()
