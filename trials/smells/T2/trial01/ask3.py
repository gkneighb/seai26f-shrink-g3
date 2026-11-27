import sys
import json
import random

from ask1 import load, to_num


def perm_p(a, b, rng, iters=2000):
    if not a or not b:
        return 1.0
    na = len(a)
    obs = abs(sum(a) / na - sum(b) / len(b))
    if obs == 0:
        return 1.0
    allv = a + b
    tot = sum(allv)
    n = len(allv)
    hits = 0
    for _ in range(iters):
        rng.shuffle(allv)
        sa = sum(allv[:na])
        d = abs(sa / na - (tot - sa) / (n - na))
        if d >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (iters + 1)


def compare(rows, goals, header, flags, label):
    rng = random.Random(12345)
    alpha = 0.05 / max(1, len(goals))
    different = False
    for g in goals:
        a, b = [], []
        for r, f in zip(rows, flags):
            if f is None or g >= len(r):
                continue
            v = to_num(r[g])
            if v is None:
                continue
            (a if f else b).append(v)
        p = perm_p(a, b, rng)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        print("%s | %s: group A n=%d mean=%.3f, group B n=%d mean=%.3f, p=%.4f"
              % (label, header[g], len(a), ma, len(b), mb, p))
        if p < alpha:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    named = "SAME"
    if "LOC_method" in header:
        li = header.index("LOC_method")
        flags = []
        for r in rows:
            v = to_num(r[li]) if li < len(r) else None
            flags.append(None if v is None else v > 50)
        print("Group A: LOC_method > 50; group B: LOC_method <= 50")
        named = compare(rows, goals, header, flags, "LOC>50")
    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        flags = []
        for r in rows:
            c = r[ci].strip().lower() if ci < len(r) else ""
            flags.append(True if c == "heads" else False if c == "tails" else None)
        print("Check: group A: coin=heads; group B: coin=tails")
        coin = compare(rows, goals, header, flags, "coin")
    print("Verdict on 50-line rule: the data %s with the senior dev."
          % ("is" if named == "DIFFERENT" else "is not clearly"))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
