import csv
import json
import sys

import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]
ALPHA = 0.05


def load(path, rows=None):
    with open(path, newline="") as f:
        data = list(csv.DictReader(f))
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def perm_test(x, g, n_perm=3000, seed=1):
    """Two-sided permutation test on difference in means. g is boolean."""
    ok = ~np.isnan(x)
    x, g = x[ok], g[ok]
    n1 = int(g.sum())
    n0 = len(x) - n1
    if n1 < 2 or n0 < 2:
        return None, None, None, n1, n0
    obs = x[g].mean() - x[~g].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(g)
        d = x[p].mean() - x[~p].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    pval = (cnt + 1) / (n_perm + 1)
    return obs, pval, (x[g].mean(), x[~g].mean()), n1, n0


def compare(data, g, label):
    out = []
    differs = False
    thr = ALPHA / len(GOALS)
    for goal in GOALS:
        if not data or goal not in data[0]:
            continue
        x = np.array([num(r[goal]) for r in data])
        obs, p, means, n1, n0 = perm_test(x, g)
        if obs is None:
            out.append(f"  {goal}: not enough data (n={n1} vs {n0})")
            continue
        sig = p < thr
        differs = differs or sig
        out.append(
            f"  {goal}: mean {means[0]:.3f} (n={n1}) vs {means[1]:.3f} (n={n0}), "
            f"diff={obs:+.3f}, p={p:.4f} -> {'differs' if sig else 'no clear difference'}"
        )
    print(label)
    print("\n".join(out))
    return differs


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rows = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(sys.argv[1], rows)
    result = {"named": "SAME", "coin": "SAME"}
    if not data:
        print("No data.")
        print("RESULT " + json.dumps(result))
        return

    loc = np.array([num(r.get("LOC_method")) for r in data])
    valid = ~np.isnan(loc)
    sub = [r for r, v in zip(data, valid) if v]
    g = loc[valid] > 50
    print(f"Rows: {len(data)}; methods with LOC > 50: {int(g.sum())}, others: {int((~g).sum())}")
    named = compare(sub, g, "Long methods (LOC > 50) vs the rest, smell rates:")
    result["named"] = "DIFFERENT" if named else "SAME"

    if "coin" in data[0]:
        cd = [r for r in data if r["coin"].strip().lower() in ("heads", "tails")]
        cg = np.array([r["coin"].strip().lower() == "heads" for r in cd])
        coin = compare(cd, cg, "Check: coin=heads vs coin=tails:")
        result["coin"] = "DIFFERENT" if coin else "SAME"

    if result["named"] == "DIFFERENT":
        print("Answer: the data supports the senior dev: methods over 50 lines differ in smell rate.")
    else:
        print("Answer: no reliable evidence that methods over 50 lines differ in smell rate.")
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
