import sys
import csv
import json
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
    except (ValueError, TypeError):
        return None


def cliffs_delta(a, b):
    bs = np.sort(b)
    less = np.searchsorted(bs, a, side="left")
    greater = len(bs) - np.searchsorted(bs, a, side="right")
    return (less.sum() - greater.sum()) / (len(a) * len(bs))


def perm_p(a, b, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    allv = np.concatenate([a, b])
    na = len(a)
    obs = abs(a.mean() - b.mean())
    cnt = 0
    for _ in range(n):
        rng.shuffle(allv)
        if abs(allv[:na].mean() - allv[na:].mean()) >= obs:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return "SAME", float("nan"), 1.0, 0.0
    p = perm_p(a, b)
    d = cliffs_delta(a, b)
    diff = "DIFFERENT" if (p < 0.05 and abs(d) >= 0.147) else "SAME"
    return diff, p, d, a.mean() - b.mean()


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    si, ri = idx["SCED"], idx["RISKS-"]

    recs = []
    for row in data:
        s = num(row[si]) if si < len(row) else None
        r = num(row[ri]) if ri < len(row) else None
        coin = row[idx["coin"]].strip().lower() if "coin" in idx and idx["coin"] < len(row) else None
        if s is None or r is None:
            continue
        recs.append((s, r, coin))

    med = float(np.median([x[0] for x in recs]))
    hi = [x[1] for x in recs if x[0] > med]
    lo = [x[1] for x in recs if x[0] <= med]
    named, p, d, md = compare(hi, lo)

    print(f"SCED median = {med}")
    print(f"Rows with SCED above median: {len(hi)}, mean RISKS- = {np.mean(hi):.3f}")
    print(f"Other rows: {len(lo)}, mean RISKS- = {np.mean(lo):.3f}")
    print(f"Mean difference = {md:.3f}, permutation p = {p:.4f}, Cliff's delta = {d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if md < 0 else "higher"
        print(f"The relaxed-schedule plans really carry {direction} risk (lower is better).")
    else:
        print("No real difference in risk: the gap is within noise.")

    coin_res = "SAME"
    if "coin" in idx:
        h = [x[1] for x in recs if x[2] == "heads"]
        t = [x[1] for x in recs if x[2] == "tails"]
        coin_res, p2, d2, md2 = compare(h, t)
        print(f"Check (coin heads vs tails): mean diff = {md2:.3f}, p = {p2:.4f}, delta = {d2:.3f} -> {coin_res}")

    print("RESULT " + json.dumps({"named": named, "coin": coin_res}))


if __name__ == "__main__":
    main()
