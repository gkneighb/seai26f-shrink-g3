import sys, csv, json
import numpy as np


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
    except Exception:
        return np.nan


def perm_test(a, b, n=4000, seed=0):
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 1.0, 0.0
    x = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    sd = x.std()
    d = obs / sd if sd > 0 else 0.0
    rng = np.random.default_rng(seed)
    cnt = 0
    na = len(a)
    for _ in range(n):
        p = rng.permutation(x)
        if abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1), d


def compare(mask, cols, label):
    verdict = "SAME"
    for name, y in cols.items():
        a, b = y[mask], y[~mask]
        p, d = perm_test(a, b)
        ma = np.nanmean(a) if len(a) else float("nan")
        mb = np.nanmean(b) if len(b) else float("nan")
        print(f"  {label} {name}: group1 n={len(a)} mean={ma:.3f}; "
              f"group2 n={len(b)} mean={mb:.3f}; p={p:.4f}, effect d={d:.3f}")
        if p < 0.025 and d >= 0.2:
            verdict = "DIFFERENT"
    return verdict


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    cols = {}
    for g in ("Is_LM+", "Is_FE+"):
        if g in idx:
            cols[g] = np.array([num(r[idx[g]]) if idx[g] < len(r) else np.nan
                                for r in data])
    loc = np.array([num(r[idx["LOC_method"]]) for r in data])
    valid = ~np.isnan(loc)
    mask = (loc > 50) & valid
    print(f"Rows: {len(data)}; LOC_method > 50: {int(mask.sum())}; others: {int((~mask).sum())}")
    print("Smell rates (1 = smelly), long (>50 LOC) vs short:")
    named = compare(mask, cols, "LOC>50")
    coin = "SAME"
    if "coin" in idx:
        c = np.array([r[idx["coin"]].strip().lower() if idx["coin"] < len(r) else ""
                      for r in data])
        m2 = c == "heads"
        print("Check with coin (heads vs tails):")
        coin = compare(m2, cols, "coin")
    if named == "DIFFERENT":
        print("Answer: yes, methods over 50 lines differ in smell rate from the rest.")
    else:
        print("Answer: no clear difference; the 50-line rule is not supported by this data.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
