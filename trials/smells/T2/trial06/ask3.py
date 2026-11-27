import sys
import json
import random

from ask1 import load, to_num


def perm_p(a, b, iters=2000, seed=1):
    if not a or not b:
        return 1.0
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    na = len(a)
    tot = sum(pool)
    n = len(pool)
    rng = random.Random(seed)
    cnt = 0
    for _ in range(iters):
        rng.shuffle(pool)
        sa = sum(pool[:na])
        d = abs(sa / na - (tot - sa) / (n - na))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(header, rows, goals, labels, name):
    """labels: list of group label (True/False/None) per row."""
    alpha = 0.05 / max(1, len(goals))
    differ = False
    for g in goals:
        a, b = [], []
        for r, lab in zip(rows, labels):
            if lab is None or g >= len(r):
                continue
            v = to_num(r[g])
            if v is None:
                continue
            (a if lab else b).append(v)
        p = perm_p(a, b)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        print(f"{name}: {header[g]} group1 n={len(a)} rate={ma:.3f}; "
              f"group2 n={len(b)} rate={mb:.3f}; p={p:.4f}")
        if p < alpha:
            differ = True
    return "DIFFERENT" if differ else "SAME"


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    loc = header.index("LOC_method") if "LOC_method" in header else None

    named = "SAME"
    if loc is not None:
        labels = []
        for r in rows:
            v = to_num(r[loc]) if loc < len(r) else None
            labels.append(None if v is None else v > 50)
        print("Rows with LOC_method > 50 (group1) vs the rest (group2):")
        named = compare(header, rows, goals, labels, "LOC>50")
    coin = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        labels = []
        for r in rows:
            c = r[ci].strip().lower() if ci < len(r) else ""
            labels.append(True if c == "heads" else False if c == "tails" else None)
        print("Check: coin heads (group1) vs tails (group2):")
        coin = compare(header, rows, goals, labels, "coin")

    if named == "DIFFERENT":
        print("Yes: methods over 50 lines differ in smell rates from the rest.")
    else:
        print("No: the data shows no real difference for the 50-line rule.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
