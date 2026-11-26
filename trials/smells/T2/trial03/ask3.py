import sys
import random
import math

from ask1 import load, num

GOALS = ["Is_LM+", "Is_FE+"]


def split_groups(header, rows, kind):
    col = {h: i for i, h in enumerate(header)}
    a, b = [], []
    for r, row in enumerate(rows):
        if kind == "named":
            i = col.get("LOC_method")
            if i is None or i >= len(row):
                continue
            v = num(row[i])
            if v is None:
                continue
            (a if v > 50 else b).append(r)
        else:
            i = col.get("coin")
            if i is None or i >= len(row):
                continue
            v = row[i].strip().lower()
            if v == "heads":
                a.append(r)
            elif v == "tails":
                b.append(r)
    return a, b


def goal_values(rows, idx, col, goal):
    i = col[goal]
    out = []
    for r in idx:
        v = num(rows[r][i]) if i < len(rows[r]) else None
        out.append(v)
    return out


def compare(xa, xb, perms=3000, seed=1):
    xa = [v for v in xa if v is not None]
    xb = [v for v in xb if v is not None]
    if len(xa) < 2 or len(xb) < 2:
        return None
    ma = sum(xa) / len(xa)
    mb = sum(xb) / len(xb)
    obs = abs(ma - mb)
    allv = xa + xb
    na = len(xa)
    n = len(allv)
    tot = sum(allv)
    m = tot / n
    sd = math.sqrt(sum((v - m) ** 2 for v in allv) / n) or 1.0
    d = (ma - mb) / sd
    rng = random.Random(seed)
    cnt = 0
    for _ in range(perms):
        s = rng.sample(allv, na)
        sa = sum(s) / na
        sb = (tot - sum(s)) / (n - na)
        if abs(sa - sb) >= obs - 1e-12:
            cnt += 1
    p = (cnt + 1) / (perms + 1)
    return ma, mb, len(xa), len(xb), d, p


def verdict(header, rows, kind, label):
    col = {h: i for i, h in enumerate(header)}
    a, b = split_groups(header, rows, kind)
    alpha = 0.05 / len(GOALS)
    different = False
    print(f"[{label}] group A n={len(a)}, group B n={len(b)}")
    for g in GOALS:
        if g not in col:
            continue
        res = compare(goal_values(rows, a, col, g), goal_values(rows, b, col, g))
        if res is None:
            print(f"  {g}: not enough data")
            continue
        ma, mb, na, nb, d, p = res
        print(f"  {g}: rate A={ma:.3f} (n={na}), rate B={mb:.3f} (n={nb}), "
              f"effect d={d:+.2f}, permutation p={p:.4f}")
        if p < alpha and abs(d) >= 0.1:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    import json
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    named = verdict(header, rows, "named", "LOC_method > 50 (A) vs others (B)")
    coin = verdict(header, rows, "coin", "coin heads (A) vs tails (B)")
    if named == "DIFFERENT":
        print("Answer: yes, methods over 50 lines differ in smell rates from the rest, "
              "so the data supports the senior dev (see rates above).")
    else:
        print("Answer: no clear difference in smell rates between methods over 50 lines "
              "and the rest; the gap is within noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
