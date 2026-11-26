import sys
import csv
import json
import math

import numpy as np


def load(path, only_rows=None):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]
    if only_rows:
        rows = [rows[i] for i in only_rows if 0 <= i < len(rows)]
    return header, rows


def col(header, rows, name):
    i = header.index(name)
    out = []
    for r in rows:
        out.append(r[i].strip() if i < len(r) else "?")
    return out


def rank_avg(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def compare(a, b):
    """Mann-Whitney U (tie-corrected normal approx) plus Cliff's delta."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = np.concatenate([a, b])
    r = rank_avg(allv)
    u1 = r[:n1].sum() - n1 * (n1 + 1) / 2
    n = n1 + n2
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum()
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - n1 * n2 / 2) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(p, delta):
    return "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"


def split_values(groups_key, risks):
    g = {}
    for k, v in zip(groups_key, risks):
        if v is None or k is None:
            continue
        g.setdefault(k, []).append(v)
    return g


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, only)
    risks = [to_float(s) if s != "?" else None for s in col(header, rows, "RISKS-")]
    sced = [to_float(s) if s != "?" else None for s in col(header, rows, "SCED")]

    vals = [s for s in sced if s is not None]
    med = float(np.median(vals))
    key = [None if s is None else ("hi" if s > med else "lo") for s in sced]
    g = split_values(key, risks)
    hi, lo = g.get("hi", []), g.get("lo", [])
    p, d = compare(hi, lo)
    named = verdict(p, d)

    print(f"SCED median = {med}")
    print(f"Relaxed half (SCED > median): n={len(hi)}, median RISKS-={np.median(hi) if hi else float('nan'):.3f}, "
          f"mean={np.mean(hi) if hi else float('nan'):.3f}")
    print(f"Other rows: n={len(lo)}, median RISKS-={np.median(lo) if lo else float('nan'):.3f}, "
          f"mean={np.mean(lo) if lo else float('nan'):.3f}")
    print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "lower" if d < 0 else "higher"
        print(f"Relaxed-schedule plans really carry {direction} risk than the others.")
    else:
        print("No real difference in risk: the gap is noise; 'relaxed is safer' looks like folklore.")

    coin_res = "SAME"
    if "coin" in header:
        ckey = [c.strip().lower() for c in col(header, rows, "coin")]
        cg = split_values(ckey, risks)
        h, t = cg.get("heads", []), cg.get("tails", [])
        cp, cd = compare(h, t)
        coin_res = verdict(cp, cd)
        print(f"Check (coin heads vs tails): p={cp:.4g}, delta={cd:.3f} -> {coin_res}")

    print("RESULT " + json.dumps({"named": named, "coin": coin_res}))


if __name__ == "__main__":
    main()
