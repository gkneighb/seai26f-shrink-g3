import csv
import sys
import json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def col(header, data, name):
    j = header.index(name)
    out = []
    for row in data:
        out.append(row[j].strip() if j < len(row) else "?")
    return out


def to_num(v):
    try:
        return float(v)
    except ValueError:
        return None


def ranks(x):
    order = np.argsort(x, kind="mergesort")
    rk = np.empty(len(x))
    xs = np.asarray(x)[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        rk[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return rk


def compare(a, b, seed=1, n_perm=5000):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    rk = ranks(allv)
    na = len(a)
    stat = rk[:na].mean() - rk[na:].mean()
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(rk))
        s = rk[p[:na]].mean() - rk[p[na:]].mean()
        if abs(s) >= abs(stat) - 1e-12:
            cnt += 1
    p = (cnt + 1) / (n_perm + 1)
    # Cliff's delta
    diff = a[:, None] - b[None, :]
    delta = ((diff > 0).sum() - (diff < 0).sum()) / diff.size
    return p, float(delta)


def verdict(p, delta):
    return "DIFFERENT" if p < 0.05 and abs(delta) >= 0.147 else "SAME"


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    sced = col(header, data, "SCED")
    risk = col(header, data, "RISKS-")
    pairs = []
    for i, (s, r) in enumerate(zip(sced, risk)):
        sv, rv = to_num(s), to_num(r)
        if sv is not None and rv is not None:
            pairs.append((i, sv, rv))
    med = float(np.median([p[1] for p in pairs]))
    hi = [p[2] for p in pairs if p[1] > med]
    lo = [p[2] for p in pairs if p[1] <= med]
    p1, d1 = compare(hi, lo)
    v1 = verdict(p1, d1)
    print(f"SCED median = {med}")
    if hi and lo:
        print(f"Relaxed (SCED > median): n={len(hi)}, mean risk={np.mean(hi):.3f}, median={np.median(hi):.3f}")
        print(f"Others: n={len(lo)}, mean risk={np.mean(lo):.3f}, median={np.median(lo):.3f}")
    print(f"Permutation p={p1:.4f}, Cliff's delta={d1:.3f}")
    if v1 == "DIFFERENT":
        direction = "less" if np.mean(hi) < np.mean(lo) else "more"
        print(f"Relaxed-schedule plans carry {direction} risk; the difference is real.")
    else:
        print("No reliable difference in risk: the relaxed-schedule claim looks like folklore.")

    v2 = "SAME"
    if "coin" in header:
        coin = col(header, data, "coin")
        h, t = [], []
        for c, r in zip(coin, risk):
            rv = to_num(r)
            if rv is None:
                continue
            c = c.lower()
            if c == "heads":
                h.append(rv)
            elif c == "tails":
                t.append(rv)
        p2, d2 = compare(h, t, seed=2)
        v2 = verdict(p2, d2)
        print(f"Coin check: p={p2:.4f}, delta={d2:.3f} -> {v2}")
    print("RESULT " + json.dumps({"named": v1, "coin": v2}))


if __name__ == "__main__":
    main()
