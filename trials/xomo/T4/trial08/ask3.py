import sys
import json
import math

import numpy as np

from ask1 import load, to_num


def ranks(a):
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    r = np.empty(len(a), dtype=float)
    i = 0
    ties = []
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        ties.append(j - i + 1)
        i = j + 1
    return r, ties


def compare(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        return {"n1": n, "n2": m, "p": 1.0, "delta": 0.0, "verdict": "SAME"}
    allv = np.concatenate([x, y])
    r, ties = ranks(allv)
    N = n + m
    U = r[:n].sum() - n * (n + 1) / 2.0
    var = n * m / 12.0 * ((N + 1) - sum(t ** 3 - t for t in ties) / (N * (N - 1.0)))
    if var <= 0:
        p = 1.0
    else:
        z = (U - n * m / 2.0) / math.sqrt(var)
        p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2.0 * U / (n * m) - 1.0
    verdict = "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"
    return {"n1": n, "n2": m, "p": p, "delta": delta,
            "med1": float(np.median(x)), "med2": float(np.median(y)),
            "verdict": verdict}


def analyse(path, subset=None):
    header, data = load(path)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    rows = []
    for n, r in enumerate(data):
        if subset is not None and n not in subset:
            continue
        risk = to_num(r[ri]) if ri < len(r) else None
        sced = to_num(r[si]) if si < len(r) else None
        coin = r[idx["coin"]].strip().lower() if "coin" in idx and idx["coin"] < len(r) else None
        rows.append((n, risk, sced, coin))
    out = {}
    valid = [t for t in rows if t[1] is not None and t[2] is not None]
    if valid:
        med = float(np.median([t[2] for t in valid]))
        hi = [t[1] for t in valid if t[2] > med]
        lo = [t[1] for t in valid if t[2] <= med]
        res = compare(hi, lo)
        res["sced_median"] = med
        out["named"] = res
    else:
        out["named"] = {"verdict": "SAME", "p": 1.0, "delta": 0.0, "n1": 0, "n2": 0}
    if "coin" in idx:
        h = [t[1] for t in rows if t[1] is not None and t[3] == "heads"]
        tl = [t[1] for t in rows if t[1] is not None and t[3] == "tails"]
        out["coin"] = compare(h, tl)
    else:
        out["coin"] = {"verdict": "SAME", "p": 1.0, "delta": 0.0, "n1": 0, "n2": 0}
    return out


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    out = analyse(path, subset)
    a = out["named"]
    print("Relaxed schedule (SCED above median) vs the rest, on RISKS- only:")
    if "med1" in a:
        print(f"  relaxed n={a['n1']} median risk={a['med1']:g}; others n={a['n2']} median risk={a['med2']:g}")
    print(f"  Mann-Whitney p={a['p']:.4g}, Cliff's delta={a['delta']:.3f} -> {a['verdict']}")
    if a["verdict"] == "SAME":
        print("  Any gap is within noise: the 'safer' claim is not supported (folklore).")
    else:
        print("  The groups really differ in risk.")
    c = out["coin"]
    print("Check, coin heads vs tails:")
    if "med1" in c:
        print(f"  heads n={c['n1']} median={c['med1']:g}; tails n={c['n2']} median={c['med2']:g}")
    print(f"  p={c['p']:.4g}, Cliff's delta={c['delta']:.3f} -> {c['verdict']}")
    print("RESULT " + json.dumps({"named": a["verdict"], "coin": c["verdict"]}))


if __name__ == "__main__":
    main()
