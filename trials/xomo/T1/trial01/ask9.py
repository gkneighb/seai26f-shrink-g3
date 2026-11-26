import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = rows[1:]
    return header, data


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def analyze(path):
    header, data = load(path)
    keep = [i for i, h in enumerate(header) if not h.endswith("X")]
    goals = [i for i in keep if header[i][-1] in "+-"]
    inputs = [i for i in keep if i not in goals and header[i][0].isupper()]
    table = [[num(r[i]) if i < len(r) else None for i in range(len(header))] for r in data]
    n = len(table)

    def stats(c):
        vals = [r[c] for r in table if r[c] is not None]
        if not vals:
            return 0, 1
        lo, hi = min(vals), max(vals)
        return lo, (hi - lo) or 1

    rng = {c: stats(c) for c in inputs}
    inputs = [c for c in inputs if any(r[c] is not None for r in table)]
    gstd = {}
    for g in goals:
        vals = [r[g] for r in table if r[g] is not None]
        if len(vals) > 1:
            m = sum(vals) / len(vals)
            gstd[g] = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1
        else:
            gstd[g] = 1

    def dist(a, b):
        s = 0
        k = 0
        for c in inputs:
            if a[c] is not None and b[c] is not None:
                d = (a[c] - b[c]) / rng[c][1]
                s += d * d
                k += 1
        return math.sqrt(s / k) if k else 1.0

    K = 5
    scores = []
    for i in range(n):
        ds = sorted((dist(table[i], table[j]), j) for j in range(n) if j != i)[:K]
        resid = 0
        for g in goals:
            v = table[i][g]
            nb = sorted(table[j][g] for _, j in ds if table[j][g] is not None)
            if v is None or not nb:
                continue
            med = nb[len(nb) // 2]
            resid += abs(v - med) / gstd[g]
        avgd = sum(d for d, _ in ds) / max(len(ds), 1)
        scores.append((resid + avgd, i))
    scores.sort(reverse=True)
    return scores


def main():
    path = sys.argv[1]
    scores = analyze(path)
    top = [i for _, i in scores[:5]]
    print("Rows whose goal values (effort, months, defects, risks) disagree most "
          "with similar plans, or that are unlike any other plan:")
    for s, i in scores[:5]:
        print(f"  row {i}: strangeness {s:.3f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
