import sys
import csv
import json
import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]
N_PERM = 5000


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return np.nan


def perm_test(a, b, rng):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan"), 1.0, len(a), len(b)
    obs = a.mean() - b.mean()
    allv = np.concatenate([a, b])
    n = len(a)
    cnt = 0
    for _ in range(N_PERM):
        p = rng.permutation(allv)
        d = p[:n].mean() - p[n:].mean()
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (N_PERM + 1), len(a), len(b)


def compare(mask, cols, label, rng):
    """mask: boolean array, True = group A. Returns SAME/DIFFERENT."""
    verdict = "SAME"
    alpha = 0.05 / len(cols)
    print(f"--- {label} ---")
    for name, vals in cols.items():
        a = vals[mask]
        b = vals[~mask]
        d, p, na, nb = perm_test(a, b, rng)
        ma = np.nanmean(a) if na else float("nan")
        mb = np.nanmean(b) if nb else float("nan")
        # for binary goals the diff of means equals Cliff's delta
        diff = p < alpha and abs(d) >= 0.147 if not np.isnan(d) else False
        print(f"{name}: groupA mean={ma:.3f} (n={na}), groupB mean={mb:.3f} (n={nb}), "
              f"diff={d:.3f}, p={p:.4f}, {'different' if diff else 'same'}")
        if diff:
            verdict = "DIFFERENT"
    return verdict


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    rng = np.random.default_rng(1)

    cols = {}
    for g in GOALS:
        if g in idx:
            cols[g] = np.array([num(r[idx[g]]) if idx[g] < len(r) else np.nan for r in data])

    loc = np.array([num(r[idx["LOC_method"]]) for r in data])
    valid = ~np.isnan(loc)
    mask = (loc > 50) & valid
    print(f"Rows: {len(data)}; LOC_method > 50: {int(mask.sum())}; others: {int((~mask).sum())}")
    named = compare(mask, {k: v for k, v in cols.items()}, "LOC_method > 50 vs rest", rng)
    if named == "DIFFERENT":
        print("Answer: the data supports the senior dev: methods over 50 lines differ in smell rates.")
    else:
        print("Answer: the data does not clearly support the 50-line rule; any gap looks like noise.")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        cm = np.array([(r[ci].strip().lower() == "heads") if ci < len(r) else False for r in data])
        coin = compare(cm, cols, "coin heads vs tails (check)", rng)
    else:
        print("No coin column; check skipped.")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
