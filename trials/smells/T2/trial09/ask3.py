import sys
import json
import random

from ask1 import load, to_num


def perm_p(a, b, n_perm=2000, seed=1):
    """Two-sided permutation test p-value for a difference in means."""
    if not a or not b:
        return 1.0
    na, nb = len(a), len(b)
    allv = a + b
    n = na + nb
    total = sum(allv)
    obs = abs(sum(a) / na - sum(b) / nb)
    rng = random.Random(seed)
    idx = range(n)
    hits = 0
    for _ in range(n_perm):
        s = sum(allv[i] for i in rng.sample(idx, na))
        d = abs(s / na - (total - s) / nb)
        if d >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def compare(groups_a, groups_b, goals, alpha=0.05):
    """groups_*: dict goal -> list of values. Returns verdict and details."""
    details = {}
    thr = alpha / max(1, len(goals))
    different = False
    for g in goals:
        a, b = groups_a[g], groups_b[g]
        p = perm_p(a, b)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        details[g] = (len(a), ma, len(b), mb, p)
        if p < thr:
            different = True
    return ("DIFFERENT" if different else "SAME"), details


def split_groups(header, rows, goals, member_fn):
    idx = {h: i for i, h in enumerate(header)}
    A = {g: [] for g in goals}
    B = {g: [] for g in goals}
    for r in rows:
        side = member_fn(r, idx)
        if side is None:
            continue
        tgt = A if side else B
        for g in goals:
            if idx[g] < len(r):
                v = to_num(r[idx[g]])
                if v is not None:
                    tgt[g].append(v)
    return A, B


def report(title, nameA, nameB, details):
    print(title)
    for g, (na, ma, nb, mb, p) in details.items():
        print(f"  {g}: {nameA} n={na} rate={ma:.3f} | {nameB} n={nb} rate={mb:.3f} | p={p:.4f}")


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals = [h for h in header if h.endswith("+")]

    def loc_fn(r, idx):
        if "LOC_method" not in idx or idx["LOC_method"] >= len(r):
            return None
        v = to_num(r[idx["LOC_method"]])
        if v is None:
            return None
        return v > 50

    A, B = split_groups(header, rows, goals, loc_fn)
    named, d1 = compare(A, B, goals)
    report("Methods with LOC_method > 50 vs the rest:", ">50", "<=50", d1)

    coin = "SAME"
    if "coin" in header:
        def coin_fn(r, idx):
            i = idx["coin"]
            if i >= len(r):
                return None
            v = r[i].strip().lower()
            if v == "heads":
                return True
            if v == "tails":
                return False
            return None
        C, D = split_groups(header, rows, goals, coin_fn)
        coin, d2 = compare(C, D, goals)
        report("Check: coin heads vs tails:", "heads", "tails", d2)

    if named == "DIFFERENT":
        print("Yes: methods over 50 lines differ from the rest in smell rates, so the data backs the senior dev.")
    else:
        print("No: the gap between methods over 50 lines and the rest is within noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
