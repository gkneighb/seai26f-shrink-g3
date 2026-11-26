import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def is_one(s):
    try:
        return float(s) == 1.0
    except ValueError:
        return False


def rank_perm_test(a, b, n_perm=20000, seed=0):
    """Two-sided permutation test on mean rank difference (Mann-Whitney-like)."""
    from scipy.stats import rankdata
    x = np.concatenate([a, b])
    r = rankdata(x)
    na = len(a)
    obs = r[:na].mean() - r[na:].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(r))
        d = r[p[:na]].mean() - r[p[na:]].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def compare(y, mask, label_a, label_b, alpha=0.01):
    a = y[mask]
    b = y[~mask]
    out = {"n_a": len(a), "n_b": len(b)}
    if len(a) < 2 or len(b) < 2:
        out.update(p=None, verdict="SAME")
        print(f"  {label_a} (n={len(a)}) vs {label_b} (n={len(b)}): too few rows to test")
        return out
    p = rank_perm_test(a, b)
    verdict = "DIFFERENT" if p < alpha else "SAME"
    print(f"  {label_a}: n={len(a)}, mean={a.mean():.4g}, median={np.median(a):.4g}")
    print(f"  {label_b}: n={len(b)}, mean={b.mean():.4g}, median={np.median(b):.4g}")
    print(f"  difference in medians ({label_a} - {label_b}): {np.median(a) - np.median(b):.4g}")
    print(f"  permutation rank test p-value: {p:.4g}")
    out.update(p=p, verdict=verdict)
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    keep = None
    if len(sys.argv) > 2:
        keep = set(int(x) for x in sys.argv[2:])
    goal = "Aws-theano-"
    gi = header.index(goal)
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None

    ys, bs, cs = [], [], []
    for i, r in enumerate(rows):
        if keep is not None and i not in keep:
            continue
        if len(r) <= max(gi, bi) or r[gi].strip() == "?" or r[bi].strip() == "?":
            continue
        try:
            y = float(r[gi])
        except ValueError:
            continue
        ys.append(y)
        bs.append(is_one(r[bi].strip()))
        cs.append(r[ci].strip().lower() if ci is not None and len(r) > ci else "?")
    y = np.array(ys)
    one = np.array(bs, dtype=bool)

    print("Question: does batch_size = 1 change the training bill (lower is better)?")
    print("Batch size 1 vs all other batch sizes:")
    named = compare(y, one, "batch_size=1", "other")
    if named["p"] is not None:
        if named["verdict"] == "DIFFERENT":
            lower = np.median(y[one]) < np.median(y[~one])
            print("  => The data agrees: batch size 1 rows have a "
                  + ("lower" if lower else "higher") + " bill.")
        else:
            print("  => The data does not show a real difference for batch size 1.")

    coin_res = {"verdict": "SAME"}
    if ci is not None:
        heads = np.array([c == "heads" for c in cs], dtype=bool)
        valid = np.array([c in ("heads", "tails") for c in cs], dtype=bool)
        print("Check: coin heads vs tails:")
        coin_res = compare(y[valid], heads[valid], "heads", "tails")

    print("RESULT " + json.dumps({"named": named["verdict"], "coin": coin_res["verdict"]}))


if __name__ == "__main__":
    main()
