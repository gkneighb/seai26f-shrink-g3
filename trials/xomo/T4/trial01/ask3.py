import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num


def avg_ranks(v):
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), float)
    s = np.asarray(v)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def compare(a, b, iters=10000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"n1": len(a), "n2": len(b), "p": 1.0, "delta": 0.0, "verdict": "SAME"}
    allv = np.concatenate([a, b])
    r = avg_ranks(allv)
    n1, n2 = len(a), len(b)
    u = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    delta = 2 * u / (n1 * n2) - 1
    obs = abs(r[:n1].mean() - r[n1:].mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(iters):
        p = rng.permutation(len(r))
        d = abs(r[p[:n1]].mean() - r[p[n1:]].mean())
        if d >= obs - 1e-12:
            cnt += 1
    pval = (cnt + 1) / (iters + 1)
    verdict = "DIFFERENT" if (pval < 0.05 and abs(delta) >= 0.147) else "SAME"
    return {"n1": n1, "n2": n2, "mean1": float(a.mean()), "mean2": float(b.mean()),
            "median1": float(np.median(a)), "median2": float(np.median(b)),
            "p": float(pval), "delta": float(delta), "verdict": verdict}


def col(header, name):
    for i, h in enumerate(header):
        if h == name:
            return i
    return None


def analyse(header, data, subset=None):
    ri = col(header, "RISKS-")
    si = col(header, "SCED")
    ci = col(header, "coin")
    rows = [n for n in range(len(data)) if subset is None or n in subset]

    def get(n, i):
        return to_num(data[n][i]) if i < len(data[n]) else None

    res = {}
    named = None
    if ri is not None and si is not None:
        pts = [(get(n, si), get(n, ri)) for n in rows]
        pts = [(s, r) for s, r in pts if s is not None and r is not None]
        med = float(np.median([s for s, _ in pts])) if pts else 0.0
        hi = [r for s, r in pts if s > med]
        lo = [r for s, r in pts if s <= med]
        named = compare(hi, lo)
        named["sced_median"] = med
    coin = None
    if ri is not None and ci is not None:
        h, t = [], []
        for n in rows:
            r = get(n, ri)
            if r is None or ci >= len(data[n]):
                continue
            c = data[n][ci].strip().lower()
            if c == "heads":
                h.append(r)
            elif c == "tails":
                t.append(r)
        coin = compare(h, t, seed=1)
    res["named"] = named
    res["coin"] = coin
    return res


def main():
    header, data = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    res = analyse(header, data, subset)
    nm, cn = res["named"], res["coin"]
    print("Relaxed schedule (SCED above median) vs the rest, on RISKS- only:")
    if nm:
        print("  SCED median:", nm["sced_median"])
        print("  relaxed: n=%d mean=%.3f median=%.3f" % (nm["n1"], nm["mean1"], nm["median1"]))
        print("  others : n=%d mean=%.3f median=%.3f" % (nm["n2"], nm["mean2"], nm["median2"]))
        print("  permutation p=%.4f, Cliff's delta=%.3f -> %s" % (nm["p"], nm["delta"], nm["verdict"]))
    if cn:
        print("Check, coin heads vs tails on RISKS-:")
        print("  heads: n=%d mean=%.3f; tails: n=%d mean=%.3f" % (cn["n1"], cn["mean1"], cn["n2"], cn["mean2"]))
        print("  permutation p=%.4f, Cliff's delta=%.3f -> %s" % (cn["p"], cn["delta"], cn["verdict"]))
    out = {"named": nm["verdict"] if nm else "SAME",
           "coin": cn["verdict"] if cn else "SAME"}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
