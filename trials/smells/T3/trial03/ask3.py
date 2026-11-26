import csv
import sys
import json
import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]


def load(path, rows_keep=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
    if rows_keep:
        rows = [rows[i] for i in rows_keep if 0 <= i < len(rows)]
    return rows


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def perm_p(a, b, n=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return 1.0
    allv = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    na = len(a)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(allv)
        if abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(rows, flags, label_a, label_b):
    """flags: list of bool (True => group a). Returns verdict."""
    alpha = 0.05 / len(GOALS)
    different = False
    for g in GOALS:
        a, b = [], []
        for row, fl in zip(rows, flags):
            if fl is None:
                continue
            v = num(row.get(g))
            if v is None:
                continue
            (a if fl else b).append(v)
        if not a or not b:
            print(f"  {g}: not enough data in one group (n={len(a)} vs {len(b)})")
            continue
        p = perm_p(a, b)
        print(f"  {g}: {label_a} rate={np.mean(a):.3f} (n={len(a)}), "
              f"{label_b} rate={np.mean(b):.3f} (n={len(b)}), "
              f"diff={np.mean(a)-np.mean(b):+.3f}, permutation p={p:.4f}")
        if p < alpha:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    path = sys.argv[1]
    keep = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, keep)

    print("Question: is LOC_method > 50 associated with smelly methods?")
    flags = []
    for r in rows:
        v = num(r.get("LOC_method"))
        flags.append(None if v is None else v > 50)
    print("Long methods (LOC>50) vs the rest:")
    named = compare(rows, flags, "LOC>50", "LOC<=50")

    coin = "SAME"
    if rows and "coin" in rows[0]:
        cflags = []
        for r in rows:
            c = (r.get("coin") or "").strip().lower()
            cflags.append(True if c == "heads" else False if c == "tails" else None)
        print("Check: coin=heads vs coin=tails:")
        coin = compare(rows, cflags, "heads", "tails")

    if named == "DIFFERENT":
        print("Answer: yes, the data supports the senior dev - methods over 50 lines "
              "differ in smell rates from the rest (see rates above).")
    else:
        print("Answer: no clear evidence that methods over 50 lines differ in smell rates.")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
