import sys
import json

import numpy as np

from ask1 import load, to_num

GOALS = ("Is_LM+", "Is_FE+")


def perm_p(a, b, n_perm=5000, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return 1.0
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        d = abs(p[:na].mean() - p[na:].mean())
        if d >= obs - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(header, rows, mask_fn, label_a, label_b):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    groups = {}
    for r in rows:
        groups.setdefault(mask_fn(r, idx), []).append(r)
    ga = groups.get(True, [])
    gb = groups.get(False, [])
    print("%s: %d rows; %s: %d rows" % (label_a, len(ga), label_b, len(gb)))
    alpha = 0.05 / max(1, len(goals))
    different = False
    for g in goals:
        i = idx[g]

        def vals(grp):
            out = []
            for r in grp:
                v = to_num(r[i]) if i < len(r) else None
                if v is not None:
                    out.append(v)
            return out
        va, vb = vals(ga), vals(gb)
        if not va or not vb:
            print("  %s: not enough data" % g)
            continue
        p = perm_p(va, vb)
        print("  %s: mean %.3f (%s) vs %.3f (%s), permutation p = %.4f"
              % (g, np.mean(va), label_a, np.mean(vb), label_b, p))
        if p < alpha:
            different = True
    return "DIFFERENT" if different else "SAME"


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}

    def loc_mask(r, idx):
        i = idx["LOC_method"]
        v = to_num(r[i]) if i < len(r) else None
        return v is not None and v > 50

    named = "SAME"
    if "LOC_method" in idx:
        rows_loc = [r for r in rows
                    if (to_num(r[idx["LOC_method"]]) if idx["LOC_method"] < len(r) else None) is not None]
        print("Methods with LOC > 50 vs the rest:")
        named = compare(header, rows_loc, loc_mask, "LOC>50", "LOC<=50")
        print("Verdict: %s" % ("the data backs the senior dev: long methods differ in smell rates"
                               if named == "DIFFERENT" else "no real difference found"))

    coin = "SAME"
    if "coin" in idx:
        def coin_mask(r, idx):
            i = idx["coin"]
            return i < len(r) and r[i].strip().lower() == "heads"
        print("Check: coin heads vs tails:")
        coin = compare(header, rows, coin_mask, "heads", "tails")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
