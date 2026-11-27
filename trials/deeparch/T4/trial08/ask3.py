import sys
import json

import numpy as np

from ask1 import load

GOAL = "Aws-theano-"


def parse_float(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def welch_and_perm(a, b, n_perm=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None, None, 1.0
    diff = a.mean() - b.mean()
    rng = np.random.default_rng(seed)
    allv = np.concatenate([a, b])
    n = len(a)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(allv)
        d = p[:n].mean() - p[n:].mean()
        if abs(d) >= abs(diff) - 1e-12:
            cnt += 1
    pm = (cnt + 1) / (n_perm + 1)
    # also rank-based permutation on medians for robustness
    cnt2 = 0
    md = np.median(a) - np.median(b)
    for _ in range(n_perm):
        p = rng.permutation(allv)
        d = np.median(p[:n]) - np.median(p[n:])
        if abs(d) >= abs(md) - 1e-12:
            cnt2 += 1
    pmed = (cnt2 + 1) / (n_perm + 1)
    return diff, md, max(min(pm, 1.0), 0.0) if True else pmed, pmed


def compare(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"p": 1.0, "diff": 0.0, "mdiff": 0.0, "pmed": 1.0}
    r = welch_and_perm(a, b)
    return {"diff": r[0], "mdiff": r[1], "p": r[2], "pmed": r[3]}


def verdict(res):
    # DIFFERENT if either mean or median test is significant (Bonferroni-ish)
    return "DIFFERENT" if min(res["p"], res["pmed"]) < 0.025 else "SAME"


def groups(header, rows, col, pred):
    gi = header.index(GOAL)
    ci = header.index(col)
    a, b = [], []
    for r in rows:
        if gi >= len(r) or ci >= len(r):
            continue
        y = parse_float(r[gi])
        if y is None:
            continue
        v = r[ci].strip()
        if v == "?" or v == "":
            continue
        (a if pred(v) else b).append(y)
    return a, b


def is_one(v):
    f = parse_float(v)
    return f is not None and f == 1.0


def analyze(path):
    header, rows = load(path)
    out = {}
    a, b = groups(header, rows, "batch_size", is_one)
    out["named"] = (a, b)
    if "coin" in header:
        a2, b2 = groups(header, rows, "coin", lambda v: v.lower() == "heads")
        out["coin"] = (a2, b2)
    return out


def main():
    path = sys.argv[1]
    groups_ = analyze(path)
    result = {}
    for key, (a, b) in groups_.items():
        res = compare(a, b)
        v = verdict(res)
        result[key] = v
        label = "batch_size == 1 vs others" if key == "named" else "coin heads vs tails"
        print(f"{label}: n={len(a)} vs n={len(b)}")
        if len(a) >= 2 and len(b) >= 2:
            print(f"  mean bill {np.mean(a):.4f} vs {np.mean(b):.4f}; "
                  f"median {np.median(a):.4f} vs {np.median(b):.4f}")
            print(f"  permutation p (mean) = {res['p']:.4f}, p (median) = {res['pmed']:.4f}")
        else:
            print("  not enough data")
        print(f"  verdict: {v}")
    result.setdefault("coin", "SAME")
    result.setdefault("named", "SAME")
    print("RESULT " + json.dumps({"named": result["named"], "coin": result["coin"]}))


if __name__ == "__main__":
    main()
