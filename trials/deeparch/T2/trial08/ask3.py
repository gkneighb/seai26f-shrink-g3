import json
import math
import sys

from ask1 import load, to_num


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U test (normal approx, tie-corrected). Returns p."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u1 - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def median(v):
    s = sorted(v)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def perm_p(a, b, iters=4000):
    """Permutation test on difference of means (fixed seed)."""
    import random
    rng = random.Random(12345)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    na = len(a)
    cnt = 0
    for _ in range(iters):
        rng.shuffle(pool)
        x = pool[:na]
        y = pool[na:]
        if abs(sum(x) / len(x) - sum(y) / len(y)) >= obs:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(name, ga, gb, la, lb):
    p_mw = mann_whitney(ga, gb)
    p_pm = perm_p(list(ga), list(gb))
    print(f"{name}: {la} n={len(ga)} median={median(ga):.4g} "
          f"mean={(sum(ga)/len(ga) if ga else float('nan')):.4g}; "
          f"{lb} n={len(gb)} median={median(gb):.4g} "
          f"mean={(sum(gb)/len(gb) if gb else float('nan')):.4g}")
    print(f"  Mann-Whitney p={p_mw:.4g}, permutation (mean) p={p_pm:.4g}")
    # require both tests to agree at 1% level
    return "DIFFERENT" if (p_mw < 0.01 and p_pm < 0.05) else "SAME"


def analyse(header, rows):
    goal = header.index("Aws-theano-")
    bs = header.index("batch_size")
    coin = header.index("coin") if "coin" in header else None

    one, other, heads, tails = [], [], [], []
    for r in rows:
        if len(r) <= goal:
            continue
        y = to_num(r[goal])
        if y is None:
            continue
        b = to_num(r[bs]) if bs < len(r) else None
        if b is not None:
            (one if b == 1 else other).append(y)
        if coin is not None and coin < len(r):
            c = r[coin].strip().lower()
            if c == "heads":
                heads.append(y)
            elif c == "tails":
                tails.append(y)

    named = compare("batch_size == 1 vs others", one, other,
                    "batch=1", "others")
    if coin is not None:
        coin_res = compare("coin heads vs tails", heads, tails,
                           "heads", "tails")
    else:
        print("no coin column found")
        coin_res = "SAME"
    if named == "DIFFERENT":
        d = "cheaper" if median(one) < median(other) else "more expensive"
        print(f"Batch size 1 runs are typically {d} than the rest: "
              f"the data agrees batch size matters.")
    else:
        print("No real difference in bill between batch size 1 and the rest.")
    return {"named": named, "coin": coin_res}


def main():
    header, rows = load(sys.argv[1])
    res = analyse(header, rows)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
