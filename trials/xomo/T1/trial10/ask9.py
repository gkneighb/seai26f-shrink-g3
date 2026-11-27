import sys, csv, json, math, random, statistics


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def analyse(path):
    header, data = load(path)
    header = [h.strip() for h in header]
    ncol = len(header)
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        elif h[0].isupper():
            inputs.append(i)
    table = []
    for r in data:
        r = r + ["?"] * (ncol - len(r))
        table.append([num(r[i]) if r[i].strip() != "?" else None for i in range(ncol)])
    # drop input columns that aren't numeric
    inputs = [i for i in inputs if sum(1 for t in table if t[i] is not None) > len(table) / 2]
    goals = [i for i in goals if sum(1 for t in table if t[i] is not None) > len(table) / 2]

    def stats(i):
        v = [t[i] for t in table if t[i] is not None]
        sd = statistics.pstdev(v) if len(v) > 1 else 1.0
        return (statistics.mean(v), sd if sd > 0 else 1.0)

    ist = {i: stats(i) for i in inputs}
    gst = {}
    for i in goals:
        v = [t[i] for t in table if t[i] is not None]
        med = statistics.median(v)
        mad = statistics.median([abs(x - med) for x in v]) * 1.4826
        if mad <= 0:
            mad = stats(i)[1]
        gst[i] = mad

    n = len(table)
    rnd = random.Random(1)
    ref = list(range(n))
    if n > 1500:
        ref = rnd.sample(ref, 1500)
    k = 10
    scores = [0.0] * n
    detail = [None] * n

    def dist(a, b):
        s, c = 0.0, 0
        for i in inputs:
            x, y = a[i], b[i]
            if x is None or y is None:
                continue
            d = (x - y) / ist[i][1]
            s += d * d
            c += 1
        return s / c if c else float("inf")

    for r in range(n):
        a = table[r]
        ds = []
        for q in ref:
            if q == r:
                continue
            ds.append((dist(a, table[q]), q))
        ds.sort()
        nb = [q for _, q in ds[:k]]
        tot = 0.0
        det = {}
        for g in goals:
            if a[g] is None:
                continue
            vals = [table[q][g] for q in nb if table[q][g] is not None]
            if not vals:
                continue
            z = (a[g] - statistics.median(vals)) / gst[g]
            det[header[g]] = round(z, 2)
            tot += z * z
        scores[r] = math.sqrt(tot)
        detail[r] = det
    return header, scores, detail


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        return
    header, scores, detail = analyse(sys.argv[1])
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    top = order[:5]
    print("Rows whose goal values (effort, months, defects, risks) deviate most from")
    print("those of the plans with the most similar inputs:")
    for r in top:
        print(f"  row {r}: score {scores[r]:.2f}  goal deviations (robust z): {detail[r]}")
    for a in sys.argv[2:]:
        try:
            r = int(a)
            print(f"  requested row {r}: score {scores[r]:.2f} {detail[r]}")
        except Exception:
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
