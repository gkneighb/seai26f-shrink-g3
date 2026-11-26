import sys
import csv
import json
import random
import math
import statistics


def load(path, rows_sel=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = [h.strip() for h in next(r)]
        rows = []
        for i, row in enumerate(r):
            if not row:
                continue
            rows.append((i, [c.strip() for c in row]))
    if rows_sel is not None:
        s = set(rows_sel)
        rows = [x for x in rows if x[0] in s]
    return header, rows


def tonum(s):
    if s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def mwu_p(a, b):
    n1, n2 = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    tie_term = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(rk for rk, (v, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u1 - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def perm_p(a, b, iters=5000, seed=1):
    rng = random.Random(seed)
    obs = abs(statistics.fmean(a) - statistics.fmean(b))
    pool = list(a) + list(b)
    n1 = len(a)
    cnt = 0
    for _ in range(iters):
        rng.shuffle(pool)
        d = abs(statistics.fmean(pool[:n1]) - statistics.fmean(pool[n1:]))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(label, a, b, na, nb):
    if len(a) < 2 or len(b) < 2:
        print(f"{label}: not enough data ({na}: {len(a)}, {nb}: {len(b)})")
        return "SAME"
    p1 = mwu_p(a, b)
    p2 = perm_p(a, b)
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    print(f"{label}:")
    print(f"  {na}: n={len(a)} mean={ma:.4f} median={statistics.median(a):.4f}")
    print(f"  {nb}: n={len(b)} mean={mb:.4f} median={statistics.median(b):.4f}")
    print(f"  mean difference = {ma - mb:.4f}")
    print(f"  Mann-Whitney p = {p1:.4g}, permutation (means) p = {p2:.4g}")
    verdict = "DIFFERENT" if (p1 < 0.01 and p2 < 0.01) else "SAME"
    print(f"  verdict: {verdict}")
    return verdict


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, sel)
    gi = header.index("Aws-theano-")
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None

    a, b, h, t = [], [], [], []
    for _, row in rows:
        if len(row) <= max(gi, bi):
            continue
        y = tonum(row[gi])
        if y is None:
            continue
        bs = tonum(row[bi])
        if bs is not None:
            (a if bs == 1 else b).append(y)
        if ci is not None and len(row) > ci:
            c = row[ci].lower()
            if c == "heads":
                h.append(y)
            elif c == "tails":
                t.append(y)

    print("Question: does batch size drive the bill (Aws-theano-, lower is better)?")
    named = compare("batch_size = 1 vs other batch sizes", a, b, "batch 1", "others")
    coin = "SAME"
    if ci is not None:
        coin = compare("Check: coin heads vs tails", h, t, "heads", "tails")
    if named == "DIFFERENT":
        better = "lower" if statistics.fmean(a) < statistics.fmean(b) else "higher"
        print(f"Answer: yes, batch size 1 runs have a reliably {better} bill than the others.")
    else:
        print("Answer: no clear evidence that batch size 1 differs from the others in bill.")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
