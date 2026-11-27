import sys
import json
import random

from ask1 import load, num, GOALS
from ask2 import to_num, is_missing


def perm_test(a, b, rng, perms=3000):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    allv = a + b
    tot = sum(allv)
    obs = abs(sum(a) / n1 - sum(b) / n2)
    cnt = 0
    for _ in range(perms):
        rng.shuffle(allv)
        s = sum(allv[:n1])
        d = abs(s / n1 - (tot - s) / n2)
        if d >= obs - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (perms + 1)


def compare(header, rows, group_fn, name, rng):
    idx = {h: i for i, h in enumerate(header)}
    gidx = [(g, idx[g]) for g in GOALS if g in idx]
    groups = {True: [], False: []}
    for k, r in enumerate(rows):
        g = group_fn(r)
        if g is None:
            continue
        groups[g].append(k)
    alpha = 0.05 / max(1, len(gidx))
    different = False
    print("%s: group A n=%d, group B n=%d" % (name, len(groups[True]), len(groups[False])))
    for g, j in gidx:
        va, vb = [], []
        for grp, out in ((True, va), (False, vb)):
            for k in groups[grp]:
                r = rows[k]
                v = r[j] if j < len(r) else "?"
                if is_missing(v):
                    continue
                x = to_num(v)
                if x is not None:
                    out.append(x)
        ma = sum(va) / len(va) if va else float("nan")
        mb = sum(vb) / len(vb) if vb else float("nan")
        d, p = perm_test(va, vb, rng)
        print("  %s: rate A=%.3f, rate B=%.3f, gap=%.3f, permutation p=%.4f"
              % (g, ma, mb, d, p))
        if p < alpha:
            different = True
    print("  -> %s" % ("DIFFERENT" if different else "SAME"))
    return "DIFFERENT" if different else "SAME"


def analyse(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    rng = random.Random(12345)

    named = "SAME"
    if "LOC_method" in idx:
        li = idx["LOC_method"]

        def loc_group(r):
            v = num(r[li]) if li < len(r) else None
            if v is None:
                return None
            return v > 50

        print("Question: methods with LOC > 50 (A) vs the rest (B)")
        named = compare(header, rows, loc_group, "LOC>50", rng)
        print("Interpretation: the senior dev's 50-line rule %s by the data."
              % ("is supported (smell rates differ)" if named == "DIFFERENT"
                 else "is not supported (gap is within noise)"))

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]

        def coin_group(r):
            v = r[ci].strip().lower() if ci < len(r) else ""
            if v == "heads":
                return True
            if v == "tails":
                return False
            return None

        print("Check: coin heads (A) vs tails (B)")
        coin = compare(header, rows, coin_group, "coin", rng)
    return {"named": named, "coin": coin}


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    res = analyse(sys.argv[1])
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
