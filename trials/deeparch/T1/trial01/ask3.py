import sys, csv, json, math, random


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def mannwhitney_p(a, b):
    n1, n2 = len(a), len(b)
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    tie = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    r1 = sum(rk for rk, (v, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (u - mu) / math.sqrt(var)
    return math.erfc(abs(z) / math.sqrt(2))


def perm_p(a, b, iters=4000, seed=1):
    rng = random.Random(seed)
    n1 = len(a)
    allv = a + b
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    tot = sum(allv)
    n = len(allv)
    cnt = 0
    for _ in range(iters):
        s = rng.sample(allv, n1)
        s1 = sum(s)
        d = abs(s1 / n1 - (tot - s1) / (n - n1))
        if d >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (iters + 1)


def compare(a, b, alpha=0.01):
    if len(a) < 3 or len(b) < 3:
        return "SAME", None, None
    p1 = perm_p(a, b)
    p2 = mannwhitney_p(a, b)
    verdict = "DIFFERENT" if (p1 < alpha and p2 < alpha) else "SAME"
    return verdict, p1, p2


def describe(name, a, b):
    def m(x):
        return sum(x) / len(x) if x else float("nan")
    def med(x):
        s = sorted(x)
        if not s:
            return float("nan")
        k = len(s)
        return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2
    print(f"{name}: group A n={len(a)} mean={m(a):.4g} median={med(a):.4g}; "
          f"group B n={len(b)} mean={m(b):.4g} median={med(b):.4g}")


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    gi = idx["Aws-theano-"]
    bi = idx["batch_size"]
    ci = idx.get("coin")

    A, B = [], []
    CH, CT = [], []
    for row in data:
        if len(row) <= gi:
            continue
        y = num(row[gi])
        if y is None:
            continue
        bs = num(row[bi]) if bi < len(row) else None
        if bs is not None:
            (A if bs == 1 else B).append(y)
        if ci is not None and ci < len(row):
            c = row[ci].strip().lower()
            if c == "heads":
                CH.append(y)
            elif c == "tails":
                CT.append(y)

    print("Question: does batch_size drive the bill (Aws-theano-, lower is better)?")
    describe("batch_size==1 (A) vs others (B)", A, B)
    v, p1, p2 = compare(A, B)
    if p1 is not None:
        print(f"permutation p={p1:.4g}, Mann-Whitney p={p2:.4g}")
    if v == "DIFFERENT":
        print("Yes: the bill differs between batch_size 1 and the rest.")
    else:
        print("No clear evidence: the gap is consistent with noise.")

    vc = "SAME"
    if ci is not None:
        describe("coin heads (A) vs tails (B)", CH, CT)
        vc, q1, q2 = compare(CH, CT)
        if q1 is not None:
            print(f"coin check: permutation p={q1:.4g}, Mann-Whitney p={q2:.4g}")

    print("RESULT " + json.dumps({"named": v, "coin": vc}))


if __name__ == "__main__":
    main()
