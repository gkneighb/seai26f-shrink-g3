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


def fnum(s):
    try:
        s = s.strip()
        if s == "?" or s == "":
            return None
        return float(s)
    except Exception:
        return None


def rank(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def perm_p(y, g, n_perm=10000, seed=0):
    """Permutation p-values for mean difference and rank difference."""
    rng = np.random.default_rng(seed)
    n = len(y)
    k = int(g.sum())
    rk = rank(y)
    out = []
    for v in (y, rk):
        obs = abs(v[g].mean() - v[~g].mean())
        cnt = 0
        done = 0
        while done < n_perm:
            m = min(1000, n_perm - done)
            idx = np.argsort(rng.random((m, n)), axis=1)[:, :k]
            sel = v[idx].sum(axis=1)
            tot = v.sum()
            diff = np.abs(sel / k - (tot - sel) / (n - k))
            cnt += int((diff >= obs - 1e-12).sum())
            done += m
        out.append((cnt + 1) / (n_perm + 1))
    return out


def compare(y, g, label):
    a, b = y[g], y[~g]
    if len(a) < 3 or len(b) < 3:
        print(f"{label}: too few rows (n={len(a)} vs {len(b)}); cannot tell -> SAME")
        return "SAME"
    p_mean, p_rank = perm_p(y, g)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    d = (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0
    print(f"{label}: n={len(a)} vs {len(b)}; mean bill {a.mean():.4g} vs {b.mean():.4g}; "
          f"median {np.median(a):.4g} vs {np.median(b):.4g}; effect size d={d:.2f}; "
          f"p(mean)={p_mean:.4f}, p(rank)={p_rank:.4f}")
    return "DIFFERENT" if (p_mean < 0.01 and p_rank < 0.01) else "SAME"


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    data = load(path, rows)
    goal = "Aws-theano-"

    def group(keyfn):
        ys, gs = [], []
        for r in data:
            y = fnum(r.get(goal, "?"))
            k = keyfn(r)
            if y is None or k is None:
                continue
            ys.append(y)
            gs.append(k)
        return np.array(ys), np.array(gs, dtype=bool)

    def bs(r):
        v = fnum(r.get("batch_size", "?"))
        return None if v is None else (v == 1)

    y, g = group(bs)
    named = compare(y, g, "batch_size=1 vs other")

    coin = "SAME"
    if data and "coin" in data[0]:
        def cf(r):
            c = (r.get("coin") or "").strip().lower()
            if c == "heads":
                return True
            if c == "tails":
                return False
            return None
        y2, g2 = group(cf)
        coin = compare(y2, g2, "coin heads vs tails")

    if named == "DIFFERENT":
        lo = "lower" if y[g].mean() < y[~g].mean() else "higher"
        print(f"Answer: yes, batch size 1 runs have a clearly {lo} bill than the rest.")
    else:
        print("Answer: no clear evidence that batch size 1 changes the bill; the gap is within noise.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
