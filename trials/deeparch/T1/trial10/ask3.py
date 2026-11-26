import sys, csv, math, random, json


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows_sel is not None:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def fnum(s):
    try:
        s = s.strip()
        if s == "?" or s == "":
            return None
        v = float(s)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def welch_p(a, b):
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    return ma - mb, se


def mannwhitney_p(a, b):
    na, nb = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    i = 0
    tie = 0.0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        rk = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = rk
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    ra = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u = ra - na * (na + 1) / 2
    mu = na * nb / 2
    var = na * nb / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def perm_p(a, b, iters=3000, seed=1):
    rnd = random.Random(seed)
    na = len(a)
    allv = a + b
    obs = abs(sum(a) / na - sum(b) / len(b))
    cnt = 0
    for _ in range(iters):
        rnd.shuffle(allv)
        d = abs(sum(allv[:na]) / na - sum(allv[na:]) / len(b))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(a, b, alpha=0.01):
    if len(a) < 3 or len(b) < 3:
        return "SAME", {"n_a": len(a), "n_b": len(b)}
    pm = mannwhitney_p(a, b)
    pp = perm_p(list(a), list(b))
    d, se = welch_p(a, b)
    info = {"n_a": len(a), "n_b": len(b), "mean_a": sum(a) / len(a),
            "mean_b": sum(b) / len(b), "diff": d, "p_perm": pp, "p_mwu": pm}
    verdict = "DIFFERENT" if (pm < alpha and pp < alpha) else "SAME"
    return verdict, info


def main():
    path = sys.argv[1]
    sel = None
    if len(sys.argv) > 2:
        try:
            sel = [int(x) for x in sys.argv[2:]]
        except ValueError:
            sel = None
    header, data = load(path, sel)
    idx = {h: i for i, h in enumerate(header)}
    gi = idx["Aws-theano-"]
    bi = idx["batch_size"]
    ci = idx.get("coin")

    g1, g2, h, t = [], [], [], []
    for row in data:
        if len(row) <= gi:
            continue
        y = fnum(row[gi])
        if y is None:
            continue
        b = fnum(row[bi]) if len(row) > bi else None
        if b is not None:
            (g1 if b == 1 else g2).append(y)
        if ci is not None and len(row) > ci:
            c = row[ci].strip().lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)

    named, info = compare(g1, g2)
    print("Bill (Aws-theano-, lower is better): batch_size == 1 vs other rows")
    print(f"  batch_size=1: n={info.get('n_a')}, mean={info.get('mean_a')}")
    print(f"  others: n={info.get('n_b')}, mean={info.get('mean_b')}")
    print(f"  diff={info.get('diff')}, p(perm)={info.get('p_perm')}, p(MWU)={info.get('p_mwu')}")
    print("Verdict:", "batch size 1 changes the bill" if named == "DIFFERENT"
          else "no reliable difference in bill for batch size 1")
    coin = "SAME"
    if ci is not None:
        coin, cinfo = compare(h, t)
        print(f"Check coin: heads n={cinfo.get('n_a')}, tails n={cinfo.get('n_b')}, "
              f"p(perm)={cinfo.get('p_perm')}, p(MWU)={cinfo.get('p_mwu')} -> {coin}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
