import sys
import json
import random
from ask1 import load, num
from ask2 import val, is_missing


def perm_p(a, b, n_perm=2000, seed=1):
    if not a or not b:
        return 1.0
    rng = random.Random(seed)
    na = len(a)
    allv = a + b
    obs = abs(sum(a) / na - sum(b) / len(b))
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(allv)
        d = abs(sum(allv[:na]) / na - sum(allv[na:]) / len(b))
        if d >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def compare(header, rows, group_fn, label_a, label_b):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    alpha = 0.05 / max(1, len(goals))
    verdict = "SAME"
    for g in goals:
        a, b = [], []
        for r in rows:
            if g >= len(r) or is_missing(r[g]):
                continue
            grp = group_fn(r)
            if grp is None:
                continue
            (a if grp else b).append(val(r[g]))
        p = perm_p(a, b)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        print(f"  {header[g]}: {label_a} rate={ma:.3f} (n={len(a)}), "
              f"{label_b} rate={mb:.3f} (n={len(b)}), p={p:.4f}")
        if p < alpha:
            verdict = "DIFFERENT"
    return verdict


def analyse(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    out = {}
    li = idx.get("LOC_method")

    def loc_group(r):
        if li is None or li >= len(r) or is_missing(r[li]):
            return None
        return num(r[li]) > 50

    print("LOC_method > 50 vs the rest:")
    out["named"] = compare(header, rows, loc_group, "LOC>50", "LOC<=50")

    ci = idx.get("coin")

    def coin_group(r):
        if ci is None or ci >= len(r):
            return None
        s = r[ci].strip().lower()
        if s == "heads":
            return True
        if s == "tails":
            return False
        return None

    print("Check: coin heads vs tails:")
    out["coin"] = compare(header, rows, coin_group, "heads", "tails")
    return out


def main():
    header, rows = load(sys.argv[1])
    out = analyse(header, rows)
    if out["named"] == "DIFFERENT":
        print("The data supports the senior dev: methods over 50 lines differ in smell rates.")
    else:
        print("The data does not show a real difference for methods over 50 lines.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
