import csv
import sys
import json
import math
import random


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        header = [h.strip() for h in next(rdr)]
        rows = []
        for i, r in enumerate(rdr):
            if only_rows is not None and i not in only_rows:
                continue
            rows.append((i, dict(zip(header, [x.strip() for x in r]))))
    return header, rows


def num(s):
    if s is None or s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return None if math.isnan(v) else v


def mann_whitney_p(a, b):
    n1, n2 = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    return math.erfc(z / math.sqrt(2))


def perm_p(a, b, iters=5000, seed=1):
    rng = random.Random(seed)
    na = len(a)
    obs = abs(sum(a) / na - sum(b) / len(b))
    pool = list(a) + list(b)
    tot = sum(pool)
    n = len(pool)
    cnt = 0
    for _ in range(iters):
        rng.shuffle(pool)
        sa = sum(pool[:na])
        d = abs(sa / na - (tot - sa) / (n - na))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(a, b):
    if len(a) < 3 or len(b) < 3:
        return "SAME", None, None
    p1 = mann_whitney_p(a, b)
    p2 = perm_p(a, b)
    verdict = "DIFFERENT" if (p1 < 0.05 and p2 < 0.05) else "SAME"
    return verdict, p1, p2


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def median(x):
    s = sorted(x)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def split(rows, pred_a, pred_b, goal):
    a, b = [], []
    for _, r in rows:
        y = num(r.get(goal))
        if y is None:
            continue
        if pred_a(r):
            a.append(y)
        elif pred_b(r):
            b.append(y)
    return a, b


def report(name, la, lb, a, b, res):
    verdict, p1, p2 = res
    print(f"{name}: {la} n={len(a)} mean={mean(a):.4g} median={median(a):.4g} | "
          f"{lb} n={len(b)} mean={mean(b):.4g} median={median(b):.4g}")
    if p1 is not None:
        print(f"  Mann-Whitney p={p1:.4g}, permutation (mean) p={p2:.4g} -> {verdict}")
    else:
        print(f"  too few rows to test -> {verdict}")


def main():
    path = sys.argv[1]
    only = None
    if len(sys.argv) > 2:
        only = set(int(x) for x in sys.argv[2:])
    header, rows = load(path, only)
    goal = "Aws-theano-"

    def is_one(r):
        v = num(r.get("batch_size"))
        return v is not None and v == 1

    def known(r):
        return num(r.get("batch_size")) is not None

    a, b = split(rows, is_one, lambda r: known(r) and not is_one(r), goal)
    res = compare(a, b)
    print("Question: does batch size 1 vs other batch sizes change the bill (lower is better)?")
    report("batch_size", "batch=1", "other", a, b, res)
    if res[0] == "DIFFERENT":
        better = "lower" if mean(a) < mean(b) else "higher"
        print(f"Answer: yes, batch size 1 gives a {better} bill than other sizes.")
    else:
        print("Answer: no clear difference; any gap is consistent with noise.")

    coin_res = "SAME"
    if "coin" in header:
        ca, cb = split(rows, lambda r: r.get("coin") == "heads",
                       lambda r: r.get("coin") == "tails", goal)
        cres = compare(ca, cb)
        coin_res = cres[0]
        report("coin check", "heads", "tails", ca, cb, cres)

    print("RESULT " + json.dumps({"named": res[0], "coin": coin_res}))


if __name__ == "__main__":
    main()
