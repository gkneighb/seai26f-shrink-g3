import sys
import csv
import json
import numpy as np

TARGET = "Aws-theano-"


def load(path, row_filter=None):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    if row_filter:
        keep = set(row_filter)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return rows


def to_float(s):
    try:
        if s is None or s.strip() == "?" or s.strip() == "":
            return None
        return float(s)
    except ValueError:
        return None


def is_one(s):
    v = to_float(s)
    return v is not None and v == 1.0


def perm_test(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    allv = np.concatenate([a, b])
    na = len(a)
    ranks = np.argsort(np.argsort(allv)).astype(float)
    # average ties approx via scipy-free method
    order = np.argsort(allv, kind="stable")
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    ranks = r

    def stat(v, idx):
        mask = np.zeros(len(v), bool)
        mask[idx] = True
        return abs(v[mask].mean() - v[~mask].mean())

    obs_m = stat(allv, np.arange(na))
    obs_r = stat(ranks, np.arange(na))
    cm = cr = 1
    for _ in range(n):
        idx = rng.permutation(len(allv))[:na]
        if stat(allv, idx) >= obs_m - 1e-12:
            cm += 1
        if stat(ranks, idx) >= obs_r - 1e-12:
            cr += 1
    return cm / (n + 1), cr / (n + 1)


def compare(rows, key_fn, label):
    a, b = [], []
    for r in rows:
        y = to_float(r.get(TARGET))
        if y is None:
            continue
        g = key_fn(r)
        if g is None:
            continue
        (a if g else b).append(y)
    a = np.array(a)
    b = np.array(b)
    if len(a) < 2 or len(b) < 2:
        print(f"{label}: not enough data (n={len(a)} vs {len(b)})")
        return "SAME"
    pm, pr = perm_test(a, b)
    print(f"{label}: group A n={len(a)} mean={a.mean():.4g} median={np.median(a):.4g}; "
          f"group B n={len(b)} mean={b.mean():.4g} median={np.median(b):.4g}")
    print(f"  permutation p (mean) = {pm:.4f}, p (rank) = {pr:.4f}")
    verdict = "DIFFERENT" if (pm < 0.05 and pr < 0.05) else "SAME"
    print(f"  verdict: {verdict}")
    return verdict


def main():
    path = sys.argv[1]
    rf = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    rows = load(path, rf)
    named = compare(rows, lambda r: is_one(r.get("batch_size", "")),
                    "batch_size == 1 (A) vs other (B), bill")
    if rows and "coin" in rows[0]:
        coin = compare(rows,
                       lambda r: (r["coin"].strip().lower() == "heads")
                       if r["coin"].strip().lower() in ("heads", "tails") else None,
                       "coin heads (A) vs tails (B), bill")
    else:
        coin = "SAME"
    if named == "DIFFERENT":
        print("Answer: the data agree that batch size 1 changes the bill.")
    else:
        print("Answer: the data do not show a real bill difference for batch size 1.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
