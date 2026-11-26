import sys
import json

import numpy as np

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def perm_test(a, b, n_perm=20000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0, float("nan")
    obs = abs(np.mean(a) - np.mean(b))
    # also use rank-based robustness: permutation on means
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        d = abs(p[:na].mean() - p[na:].mean())
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1), obs


def mann_whitney_p(a, b):
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return None


def compare(name, a, b):
    if len(a) < 3 or len(b) < 3:
        print(f"{name}: not enough data (n={len(a)} vs {len(b)}) -> SAME")
        return "SAME"
    p_perm, diff = perm_test(a, b, n_perm=5000)
    p_mw = mann_whitney_p(a, b)
    # log-scale permutation too, bills are positive and skewed
    la = np.log(np.clip(a, 1e-12, None))
    lb = np.log(np.clip(b, 1e-12, None))
    p_log, _ = perm_test(la, lb, n_perm=5000)
    ps = [p_perm, p_log] + ([p_mw] if p_mw is not None else [])
    p = float(np.median(ps))
    print(f"{name}: n={len(a)} vs {len(b)}, mean {np.mean(a):.4f} vs {np.mean(b):.4f}, "
          f"median {np.median(a):.4f} vs {np.median(b):.4f}, "
          f"p(perm)={p_perm:.4f}, p(log perm)={p_log:.4f}"
          + (f", p(MW)={p_mw:.4f}" if p_mw is not None else ""))
    verdict = "DIFFERENT" if p < 0.01 else "SAME"
    print(f"  verdict: {verdict} (combined p={p:.4f})")
    return verdict


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None

    named_a, named_b, coin_a, coin_b = [], [], [], []
    for r in rows:
        if len(r) <= max(gi, bi):
            continue
        y = to_float(r[gi])
        if y is None:
            continue
        bs = to_float(r[bi])
        if bs is not None:
            (named_a if bs == 1 else named_b).append(y)
        if ci is not None and len(r) > ci:
            c = r[ci].strip().lower()
            if c == "heads":
                coin_a.append(y)
            elif c == "tails":
                coin_b.append(y)

    print("Does batch size 1 vs other batch sizes change the training bill?")
    named = compare("batch_size==1 vs others", named_a, named_b)
    print("Check: coin heads vs tails")
    coin = compare("coin heads vs tails", coin_a, coin_b)
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
