import sys
import csv
import json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        data = list(r)
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return data


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def perm_p(a, b, n=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 1.0, float("nan")
    obs = a.mean() - b.mean()
    allv = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    na = len(a)
    cnt = 0
    chunk = 500
    done = 0
    while done < n:
        k = min(chunk, n - done)
        idx = np.argsort(rng.random((k, len(allv))), axis=1)
        pa = allv[idx[:, :na]].mean(axis=1)
        pb = allv[idx[:, na:]].mean(axis=1)
        cnt += np.sum(np.abs(pa - pb) >= abs(obs) - 1e-12)
        done += k
    return (cnt + 1) / (n + 1), obs


def compare(data, mask, goals, label_a, label_b):
    alpha = 0.05 / len(goals)
    different = False
    for g in goals:
        va = [num(d[g]) for d, m in zip(data, mask) if m]
        vb = [num(d[g]) for d, m in zip(data, mask) if not m]
        p, diff = perm_p(va, vb)
        ma = np.nanmean(va) if len(va) else float("nan")
        mb = np.nanmean(vb) if len(vb) else float("nan")
        print(f"  {g}: {label_a} n={len(va)} mean={ma:.3f} | {label_b} n={len(vb)} mean={mb:.3f} | p={p:.4f}")
        if p < alpha:
            different = True
    return different


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(path, rows)
    goals = ["Is_LM+", "Is_FE+"]
    print(f"Rows used: {len(data)}")

    mask = [num(d["LOC_method"]) > 50 for d in data]
    print("LOC_method > 50 vs. the rest:")
    named = compare(data, mask, goals, "LOC>50", "LOC<=50")
    print("Verdict: the data " + ("DOES show methods over 50 lines differ in smell rate." if named
                                   else "does NOT clearly show a difference."))

    coin = False
    if data and "coin" in data[0]:
        cmask = [d["coin"].strip().lower() == "heads" for d in data]
        print("Check: coin heads vs tails:")
        coin = compare(data, cmask, goals, "heads", "tails")

    res = {"named": "DIFFERENT" if named else "SAME",
           "coin": "DIFFERENT" if coin else "SAME"}
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
