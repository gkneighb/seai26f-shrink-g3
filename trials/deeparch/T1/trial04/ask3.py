import sys
import csv
import random
import math


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows_sel is not None:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        s = s.strip()
        if s == "?" or s == "":
            return None
        return float(s)
    except Exception:
        return None


def mann_whitney_p(a, b):
    n1, n2 = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    tie = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(len(allv)) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u1 - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def perm_p(a, b, iters=4000, seed=1):
    rng = random.Random(seed)
    na = len(a)
    allv = a + b
    obs = abs(sum(a) / na - sum(b) / len(b))
    cnt = 0
    for _ in range(iters):
        rng.shuffle(allv)
        x = allv[:na]
        y = allv[na:]
        if abs(sum(x) / na - sum(y) / len(y)) >= obs:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(a, b):
    if len(a) < 3 or len(b) < 3:
        return "SAME", None, None
    p1 = perm_p(list(a), list(b))
    p2 = mann_whitney_p(a, b)
    verdict = "DIFFERENT" if (p1 < 0.01 and p2 < 0.01) else "SAME"
    return verdict, p1, p2


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def median(x):
    s = sorted(x)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def split(header, data, col, pred_a):
    ci = header.index(col)
    gi = header.index("Aws-theano-")
    a, b = [], []
    for row in data:
        if len(row) <= max(ci, gi):
            continue
        y = num(row[gi])
        if y is None or row[ci].strip() == "?":
            continue
        (a if pred_a(row[ci].strip()) else b).append(y)
    return a, b


def is_one(s):
    v = num(s)
    return v is not None and v == 1.0


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, sel)
    result = {}

    a, b = split(header, data, "batch_size", is_one)
    v, p1, p2 = compare(a, b)
    print("Bill (Aws-theano-, lower is better): batch_size == 1 vs other")
    print("  batch_size=1: n=%d mean=%.4f median=%.4f" % (len(a), mean(a), median(a)))
    print("  others:       n=%d mean=%.4f median=%.4f" % (len(b), mean(b), median(b)))
    if p1 is not None:
        print("  permutation p=%.4f, rank-test p=%.4f" % (p1, p2))
    if v == "DIFFERENT":
        print("The data agrees: batch size 1 rows have a different bill.")
    else:
        print("The data does not show a real difference for batch size 1; any gap is noise.")
    result["named"] = v

    if "coin" in header:
        a, b = split(header, data, "coin", lambda s: s == "heads")
        v2, p1, p2 = compare(a, b)
        print("Check, coin heads vs tails: n=%d/%d mean %.4f vs %.4f -> %s"
              % (len(a), len(b), mean(a), mean(b), v2))
        result["coin"] = v2
    else:
        result["coin"] = "SAME"

    import json
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
