import csv
import sys
import json
import numpy as np

GOALS = ["Is_LM+", "Is_FE+"]


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def load(path, rows=None):
    with open(path, newline="") as f:
        data = list(csv.DictReader(f))
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def perm_p(a, b, n=5000, seed=1):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    k = len(a)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(allv)
        if abs(p[:k].mean() - p[k:].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1), obs


def compare(data, mask, label):
    verdict = "SAME"
    print(f"Comparison: {label}")
    print(f"  group sizes: {int(mask.sum())} vs {int((~mask).sum())}")
    for g in GOALS:
        vals = np.array([num(r.get(g, "?")) if num(r.get(g, "?")) is not None else np.nan
                         for r in data])
        ok = ~np.isnan(vals)
        a = vals[mask & ok]
        b = vals[(~mask) & ok]
        if len(a) < 2 or len(b) < 2:
            print(f"  {g}: not enough data")
            continue
        p, d = perm_p(a, b)
        print(f"  {g}: rate {a.mean():.3f} vs {b.mean():.3f} (diff {a.mean()-b.mean():+.3f}), p={p:.4f}")
        if p < 0.025:
            verdict = "DIFFERENT"
    print(f"  verdict: {verdict}")
    return verdict


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(path, rows)
    res = {"named": "SAME", "coin": "SAME"}
    loc = np.array([num(r.get("LOC_method", "?")) if num(r.get("LOC_method", "?")) is not None
                    else np.nan for r in data])
    valid = ~np.isnan(loc)
    sub = [r for r, v in zip(data, valid) if v]
    locv = loc[valid]
    mask = locv > 50
    res["named"] = compare(sub, mask, "LOC_method > 50 vs others")
    if res["named"] == "DIFFERENT":
        print("Answer: the data shows methods over 50 lines differ in smell rate from the rest.")
    else:
        print("Answer: no reliable difference in smell rates between methods over 50 lines and others.")
    if data and "coin" in data[0]:
        cm = np.array([r["coin"].strip().lower() == "heads" for r in data])
        res["coin"] = compare(data, cm, "coin heads vs tails (sanity check)")
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
