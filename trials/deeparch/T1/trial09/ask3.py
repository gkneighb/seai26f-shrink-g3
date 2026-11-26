import csv
import sys
import json
import random
import math
import statistics

GOAL = "Aws-theano-"


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
    if rows_sel is not None:
        rows = [rows[i] for i in rows_sel if 0 <= i < len(rows)]
    return rows


def num(s):
    try:
        if s is None or s.strip() == "?" or s.strip() == "":
            return None
        v = float(s)
        if math.isnan(v):
            return None
        return v
    except ValueError:
        return None


def tstat(a, b):
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return 0.0 if ma == mb else float("inf")
    return (ma - mb) / se


def perm_p(a, b, iters=3000, seed=12345):
    rng = random.Random(seed)
    obs = abs(tstat(a, b))
    allv = a + b
    na = len(a)
    cnt = 0
    for _ in range(iters):
        rng.shuffle(allv)
        if abs(tstat(allv[:na], allv[na:])) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(name, a, b):
    if len(a) < 3 or len(b) < 3:
        print(f"{name}: not enough data (n={len(a)} vs {len(b)}) -> SAME")
        return "SAME"
    p = perm_p(a, b)
    ma, mb = statistics.mean(a), statistics.mean(b)
    print(f"{name}: group A n={len(a)} mean={ma:.4g} median={statistics.median(a):.4g}; "
          f"group B n={len(b)} mean={mb:.4g} median={statistics.median(b):.4g}; "
          f"permutation p={p:.4g}")
    verdict = "DIFFERENT" if p < 0.01 else "SAME"
    print(f"  -> {verdict}")
    return verdict


def split(rows, keyfn):
    a, b = [], []
    for r in rows:
        y = num(r.get(GOAL))
        if y is None:
            continue
        k = keyfn(r)
        if k is None:
            continue
        (a if k else b).append(y)
    return a, b


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, sel)

    def bs(r):
        v = num(r.get("batch_size"))
        if v is None:
            return None
        return v == 1

    a, b = split(rows, bs)
    print("Question: does batch size 1 vs other batch sizes change the bill (lower is better)?")
    named = compare("batch_size==1 (A) vs others (B)", a, b)
    if named == "DIFFERENT":
        print("Data says the bill differs by batch size 1 vs others; "
              + ("batch size 1 is cheaper." if statistics.mean(a) < statistics.mean(b)
                 else "batch size 1 is more expensive."))
    else:
        print("Data does not show a real bill difference for batch size 1.")

    coin = "SAME"
    if rows and "coin" in rows[0]:
        def ck(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        ca, cb = split(rows, ck)
        coin = compare("coin heads (A) vs tails (B)", ca, cb)

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
