import sys
import json
import random

from ask1 import load, num

GOALS = ["Is_LM+", "Is_FE+"]
PERMS = 2000
ALPHA = 0.05 / len(GOALS)
MIN_EFFECT = 0.05


def perm_test(vals, flags, rng):
    pairs = [(v, f) for v, f in zip(vals, flags) if v is not None and f is not None]
    a = [v for v, f in pairs if f]
    b = [v for v, f in pairs if not f]
    if not a or not b:
        return None, None, len(a), len(b), 1.0
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    diff = ma - mb
    allv = [v for v, _ in pairs]
    na, n = len(a), len(allv)
    total = sum(allv)
    obs = abs(diff)
    cnt = 0
    for _ in range(PERMS):
        s = sum(rng.sample(allv, na))
        d = s / na - (total - s) / (n - na)
        if abs(d) >= obs - 1e-12:
            cnt += 1
    p = (cnt + 1) / (PERMS + 1)
    return ma, mb, na, len(b), p


def compare(header, rows, flags, label, seed):
    rng = random.Random(seed)
    col = {h: i for i, h in enumerate(header)}
    different = False
    print(f"{label}:")
    for g in GOALS:
        if g not in col:
            continue
        i = col[g]
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        ma, mb, na, nb, p = perm_test(vals, flags, rng)
        if ma is None:
            print(f"  {g}: not enough data in one group (n={na} vs {nb})")
            continue
        print(f"  {g}: rate {ma:.3f} (n={na}) vs {mb:.3f} (n={nb}), "
              f"gap {ma - mb:+.3f}, permutation p={p:.4f}")
        if p < ALPHA and abs(ma - mb) >= MIN_EFFECT:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    path = sys.argv[1]
    header, rows = load(path)
    col = {h: i for i, h in enumerate(header)}

    named = "SAME"
    if "LOC_method" in col:
        i = col["LOC_method"]
        flags = []
        for r in rows:
            v = num(r[i]) if i < len(r) else None
            flags.append(None if v is None else v > 50)
        named = compare(header, rows, flags, "LOC_method > 50 vs the rest", 11)
    else:
        print("LOC_method column not found")

    coin = "SAME"
    if "coin" in col:
        i = col["coin"]
        flags = []
        for r in rows:
            v = r[i].strip().lower() if i < len(r) else ""
            flags.append(True if v == "heads" else False if v == "tails" else None)
        coin = compare(header, rows, flags, "Check: coin heads vs tails", 22)

    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev - methods over 50 lines "
              "differ in smell rates from the rest.")
    else:
        print("Answer: the data does not show a real difference for the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
