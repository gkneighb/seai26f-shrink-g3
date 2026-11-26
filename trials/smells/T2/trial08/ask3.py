import sys
import json
import random

from ask1 import load, num


def perm_p(a, b, rng, iters=3000):
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 1.0, 0.0
    allv = a + b
    obs = sum(a) / na - sum(b) / nb
    cnt = 0
    for _ in range(iters):
        rng.shuffle(allv)
        d = sum(allv[:na]) / na - sum(allv[na:]) / nb
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1), obs


def compare(header, rows, goals, labels, name_a, name_b):
    rng = random.Random(1)
    alpha = 0.05 / max(1, len(goals))
    differs = False
    for g in goals:
        a, b = [], []
        for r, lab in zip(rows, labels):
            if lab is None or g >= len(r) or r[g].strip() == "?":
                continue
            v = num(r[g])
            if v is None:
                continue
            (a if lab else b).append(v)
        p, d = perm_p(a, b, rng)
        ma = sum(a) / len(a) if a else float("nan")
        mb = sum(b) / len(b) if b else float("nan")
        print(f"  {header[g]}: {name_a} n={len(a)} rate={ma:.3f} | "
              f"{name_b} n={len(b)} rate={mb:.3f} | diff={d:+.3f} p={p:.4f}")
        if p < alpha:
            differs = True
    return "DIFFERENT" if differs else "SAME"


def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    result = {"named": "SAME", "coin": "SAME"}

    if "LOC_method" in header:
        li = header.index("LOC_method")
        labels = []
        for r in rows:
            v = num(r[li]) if li < len(r) else None
            labels.append(None if v is None else v > 50)
        print("Methods with LOC > 50 vs the rest:")
        result["named"] = compare(header, rows, goals, labels, ">50", "<=50")

    if "coin" in header:
        ci = header.index("coin")
        labels = []
        for r in rows:
            v = r[ci].strip().lower() if ci < len(r) else ""
            labels.append(True if v == "heads" else False if v == "tails" else None)
        print("Check: coin heads vs tails:")
        result["coin"] = compare(header, rows, goals, labels, "heads", "tails")

    if result["named"] == "DIFFERENT":
        print("Answer: the data supports the senior dev: methods over 50 lines "
              "differ in smell rate from the rest.")
    else:
        print("Answer: no reliable difference found for the 50-line cut-off.")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
