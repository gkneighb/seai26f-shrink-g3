import csv
import json
import sys

import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]
ALPHA = 0.05 / len(GOALS)   # Bonferroni across the two goals
MIN_H = 0.1                 # minimum effect size (Cohen's h) to count as a real gap
PERMS = 4000


def num(s):
    s = (s or "").strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load(path, only_rows=None):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if only_rows is not None:
        keep = set(only_rows)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def cohen_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def perm_test(a, b, rng):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    count = 0
    for _ in range(PERMS):
        rng.shuffle(allv)
        d = abs(allv[:na].mean() - allv[na:].mean())
        if d >= obs - 1e-12:
            count += 1
    return (count + 1) / (PERMS + 1)


def compare(label, rows, groupfn, nameA, nameB, rng):
    verdict = "SAME"
    print(f"\n== {label}: {nameA} vs {nameB} ==")
    for g in GOALS:
        A, B = [], []
        for r in rows:
            grp = groupfn(r)
            v = num(r.get(g))
            if grp is None or v is None:
                continue
            (A if grp else B).append(v)
        if len(A) < 2 or len(B) < 2:
            print(f"{g}: not enough data (n={len(A)} vs {len(B)})")
            continue
        pa, pb = float(np.mean(A)), float(np.mean(B))
        p = perm_test(A, B, rng)
        h = cohen_h(pa, pb)
        diff = p < ALPHA and abs(h) >= MIN_H
        if diff:
            verdict = "DIFFERENT"
        print(f"{g}: {nameA} rate={pa:.3f} (n={len(A)}), {nameB} rate={pb:.3f} (n={len(B)}), "
              f"p={p:.4f}, effect h={h:+.3f} -> {'differ' if diff else 'no real difference'}")
    return verdict


def main():
    path = sys.argv[1]
    only = None
    if len(sys.argv) > 2:
        only = [int(x) for x in sys.argv[2:] if x.strip().lstrip("-").isdigit()]
    rows = load(path, only)
    rng = np.random.default_rng(1)

    def loc_group(r):
        v = num(r.get("LOC_method"))
        if v is None:
            return None
        return v > 50

    named = compare("Senior dev's rule", rows, loc_group,
                    "LOC>50", "LOC<=50", rng)

    coin = "SAME"
    if rows and "coin" in rows[0]:
        def coin_group(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        coin = compare("Sanity check", rows, coin_group, "heads", "tails", rng)

    print()
    if named == "DIFFERENT":
        print("Answer: yes, the data supports the senior dev - methods over 50 lines "
              "have a different smell rate than shorter ones.")
    else:
        print("Answer: no, the data does not show a real difference in smell rates "
              "between methods over 50 lines and the rest.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
