import sys
import json

import numpy as np

from ask1 import load, to_num


def ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def compare(a, b, perms=5000, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return {"n1": n1, "n2": n2, "p": 1.0, "delta": 0.0, "verdict": "SAME"}
    allv = np.concatenate([a, b])
    r = ranks(allv)
    u = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    delta = 2 * u / (n1 * n2) - 1
    obs = abs(r[:n1].mean() - r[n1:].mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(perms):
        p = rng.permutation(len(r))
        d = abs(r[p[:n1]].mean() - r[p[n1:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    pval = (cnt + 1) / (perms + 1)
    verdict = "DIFFERENT" if (pval < 0.05 and abs(delta) >= 0.147) else "SAME"
    return {"n1": n1, "n2": n2, "p": pval, "delta": float(delta),
            "mean1": float(a.mean()), "mean2": float(b.mean()),
            "verdict": verdict}


def col_index(header, name):
    for i, h in enumerate(header):
        if h == name:
            return i
    return None


def analyse(header, data):
    ri = col_index(header, "RISKS-")
    si = col_index(header, "SCED")
    ci = col_index(header, "coin")
    risks = [to_num(r[ri]) if ri is not None and ri < len(r) else None for r in data]
    out = {}

    named = {"verdict": "SAME"}
    if si is not None and ri is not None:
        sced = [to_num(r[si]) if si < len(r) else None for r in data]
        known = [v for v in sced if v is not None]
        if known:
            med = float(np.median(known))
            a = [risks[k] for k in range(len(data))
                 if sced[k] is not None and sced[k] > med and risks[k] is not None]
            b = [risks[k] for k in range(len(data))
                 if sced[k] is not None and sced[k] <= med and risks[k] is not None]
            named = compare(a, b)
            named["median_SCED"] = med
    out["named"] = named

    coin = {"verdict": "SAME"}
    if ci is not None and ri is not None:
        a, b = [], []
        for k, r in enumerate(data):
            if risks[k] is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                a.append(risks[k])
            elif c == "tails":
                b.append(risks[k])
        coin = compare(a, b)
    out["coin"] = coin
    return out


def main():
    header, data = load(sys.argv[1])
    res = analyse(header, data)
    n, c = res["named"], res["coin"]
    print("Relaxed schedule (SCED above median) vs the rest, on RISKS- (lower is better):")
    if "mean1" in n:
        print(f"  relaxed: n={n['n1']} mean risk={n['mean1']:.3f}; others: n={n['n2']} "
              f"mean risk={n['mean2']:.3f}; p={n['p']:.4f}; Cliff's delta={n['delta']:.3f} "
              f"-> {n['verdict']}")
    else:
        print("  not enough data -> SAME")
    if "mean1" in c:
        print(f"Check, coin heads vs tails: heads mean={c['mean1']:.3f}, tails mean={c['mean2']:.3f}; "
              f"p={c['p']:.4f}; Cliff's delta={c['delta']:.3f} -> {c['verdict']}")
    print("RESULT " + json.dumps({"named": n["verdict"], "coin": c["verdict"]}))


if __name__ == "__main__":
    main()
