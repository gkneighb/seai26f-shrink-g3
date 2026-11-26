import sys
import json
import random

from ask1 import load, num


def perm_p(a, b, iters=3000, seed=1):
    """Two-sided permutation test on difference of means."""
    if not a or not b:
        return 1.0, 0.0
    na = len(a)
    vals = a + b
    obs = sum(a) / na - sum(b) / len(b)
    rng = random.Random(seed)
    tot = sum(vals)
    nb = len(b)
    hits = 0
    for _ in range(iters):
        rng.shuffle(vals)
        s = sum(vals[:na])
        d = s / na - (tot - s) / nb
        if abs(d) >= abs(obs) - 1e-12:
            hits += 1
    return (hits + 1) / (iters + 1), obs


def compare(header, rows, goals, label_fn):
    out = {}
    for g in goals:
        a, b = [], []
        for r in rows:
            lab = label_fn(r)
            if lab is None or g >= len(r):
                continue
            v = num(r[g])
            if v is None:
                continue
            (a if lab else b).append(v)
        p, d = perm_p(a, b)
        out[header[g]] = {
            "n_a": len(a), "n_b": len(b),
            "mean_a": sum(a) / len(a) if a else None,
            "mean_b": sum(b) / len(b) if b else None,
            "diff": d, "p": p,
        }
    return out


def verdict(res, alpha=0.05):
    if not res:
        return "SAME"
    thr = alpha / len(res)
    for v in res.values():
        if v["p"] < thr:
            return "DIFFERENT"
    return "SAME"


def analyse(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]

    loc = header.index("LOC_method") if "LOC_method" in header else None

    def loc_label(r):
        if loc is None or loc >= len(r):
            return None
        v = num(r[loc])
        if v is None:
            return None
        return v > 50

    named = compare(header, rows, goals, loc_label)

    if "coin" in header:
        ci = header.index("coin")

        def coin_label(r):
            if ci >= len(r):
                return None
            s = r[ci].strip().lower()
            if s == "heads":
                return True
            if s == "tails":
                return False
            return None
        coin = compare(header, rows, goals, coin_label)
    else:
        coin = {}
    return named, coin


def show(title, res):
    print(title)
    for g, v in res.items():
        ma = "n/a" if v["mean_a"] is None else f"{v['mean_a']:.3f}"
        mb = "n/a" if v["mean_b"] is None else f"{v['mean_b']:.3f}"
        print(f"  {g}: rate {ma} (n={v['n_a']}) vs {mb} (n={v['n_b']}), "
              f"diff={v['diff']:.3f}, permutation p={v['p']:.4f}")


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    named, coin = analyse(sys.argv[1])
    show("Methods with LOC_method > 50 vs the rest (smell rates):", named)
    nv = verdict(named)
    print(f"Verdict: {nv}")
    if coin:
        show("Check: coin = heads vs tails:", coin)
    cv = verdict(coin)
    print(f"Check verdict: {cv}")
    if nv == "DIFFERENT":
        print("The data backs the senior dev: methods over 50 lines are "
              "flagged smelly at a clearly different rate.")
    else:
        print("The data does not show a real difference for the 50-line rule.")
    print("RESULT " + json.dumps({"named": nv, "coin": cv}))


if __name__ == "__main__":
    main()
