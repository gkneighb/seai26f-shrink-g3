import sys, csv, json
import numpy as np


def load(path, rows=None):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    header = [h.strip() for h in r[0]]
    data = [x for x in r[1:] if x]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def col(header, data, name):
    i = header.index(name)
    return [row[i].strip() if i < len(row) else "?" for row in data]


def avg_ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    s = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def compare(a, b, n_perm=5000, seed=1):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0, 0.0
    allv = np.concatenate([a, b])
    rk = avg_ranks(allv)
    na = len(a)
    obs = abs(rk[:na].mean() - rk[na:].mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(rk)
        if abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            cnt += 1
    pval = (cnt + 1) / (n_perm + 1)
    # Cliff's delta
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    delta = (gt - lt) / (len(a) * len(b))
    verdict = "DIFFERENT" if (pval < 0.05 and abs(delta) >= 0.147) else "SAME"
    return verdict, pval, delta


def pairs(header, data, groupvals):
    risks = col(header, data, "RISKS-")
    out = []
    for g, r in zip(groupvals, risks):
        if g is None or r == "?" or r == "":
            continue
        try:
            out.append((g, float(r)))
        except ValueError:
            pass
    return out


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)

    sced = col(header, data, "SCED")
    vals = []
    for s in sced:
        try:
            vals.append(float(s))
        except ValueError:
            vals.append(None)
    known = [v for v in vals if v is not None]
    med = float(np.median(known))
    groups = [None if v is None else (v > med) for v in vals]
    p = pairs(header, data, groups)
    hi = [r for g, r in p if g]
    lo = [r for g, r in p if not g]
    named, pv, d = compare(hi, lo)

    print(f"SCED median = {med}")
    print(f"Relaxed (SCED > median): n={len(hi)}, mean risk={np.mean(hi):.3f}, median={np.median(hi):.3f}")
    print(f"Others: n={len(lo)}, mean risk={np.mean(lo):.3f}, median={np.median(lo):.3f}")
    print(f"Permutation p={pv:.4f}, Cliff's delta={d:.3f}")
    if named == "DIFFERENT":
        direction = "less" if np.mean(hi) < np.mean(lo) else "more"
        print(f"The relaxed plans really differ: they carry {direction} risk.")
    else:
        print("No real difference in risk: the gap is noise, so the folklore is not supported.")

    coin_res = "SAME"
    if "coin" in header:
        cv = col(header, data, "coin")
        cg = []
        for c in cv:
            c = c.lower()
            cg.append(True if c == "heads" else (False if c == "tails" else None))
        cp = pairs(header, data, cg)
        h = [r for g, r in cp if g]
        t = [r for g, r in cp if not g]
        coin_res, cpv, cd = compare(h, t)
        print(f"Coin check: heads n={len(h)}, tails n={len(t)}, p={cpv:.4f}, delta={cd:.3f} -> {coin_res}")

    print("RESULT " + json.dumps({"named": named, "coin": coin_res}))


if __name__ == "__main__":
    main()
