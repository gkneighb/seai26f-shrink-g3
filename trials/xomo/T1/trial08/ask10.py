import csv, sys, json, random, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append((i, h))
        else:
            if h == "DATA":
                continue
            feats.append(i)
    return feats, goals


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def build(header, rows):
    feats, goals = roles(header)
    gi = [i for i, _ in goals]
    sign = [1 if h.endswith("-") else -1 for _, h in goals]
    valid = []
    G = {}
    for n, r in enumerate(rows):
        vals = [num(r[i]) if i < len(r) else None for i in gi]
        if any(v is None for v in vals):
            continue
        G[n] = [v * s for v, s in zip(vals, sign)]  # minimise
        valid.append(n)
    k = len(gi)
    lo = [min(G[n][j] for n in valid) for j in range(k)]
    hi = [max(G[n][j] for n in valid) for j in range(k)]
    score = {}
    for n in valid:
        t = 0
        for j in range(k):
            d = (hi[j] - lo[j]) or 1
            t += ((G[n][j] - lo[j]) / d) ** 2
        score[n] = math.sqrt(t / k)
    # features
    F = {}
    stats = {}
    for i in feats:
        vs = [num(rows[n][i]) for n in valid if i < len(rows[n])]
        vs = [v for v in vs if v is not None]
        if vs:
            stats[i] = (min(vs), max(vs))
    for n in valid:
        F[n] = {}
        for i in feats:
            s = rows[n][i] if i < len(rows[n]) else "?"
            if s == "?":
                continue
            v = num(s)
            if v is not None and i in stats:
                a, b = stats[i]
                F[n][i] = (v - a) / ((b - a) or 1)
            else:
                F[n][i] = s
    return valid, score, F


def dist(a, b):
    t = 0
    for i in set(a) & set(b):
        x, y = a[i], b[i]
        if isinstance(x, float) and isinstance(y, float):
            t += (x - y) ** 2
        else:
            t += 0 if x == y else 1
    return t


def picker(valid, score, F, rng, budget=12):
    first = rng.sample(valid, min(8, len(valid)))
    seen = set(first)
    ranked = sorted(first, key=lambda n: score[n])
    for anchor in ranked[:2]:
        rest = [n for n in valid if n not in seen]
        rest.sort(key=lambda n: dist(F[anchor], F[n]))
        for n in rest[:2]:
            if len(seen) < budget:
                seen.add(n)
    rest = [n for n in valid if n not in seen]
    while len(seen) < min(budget, len(valid)) and rest:
        seen.add(rest.pop())
    return min(seen, key=lambda n: score[n]), seen


def random_way(valid, score, rng):
    s = rng.sample(valid, min(12, len(valid)))
    return min(s, key=lambda n: score[n]), s


def main():
    header, rows = load(sys.argv[1])
    valid, score, F = build(header, rows)
    rng = random.Random(1)
    pick, seen = picker(valid, score, F, rng)
    rnd, rs = random_way(valid, score, rng)
    best = min(valid, key=lambda n: score[n])
    vals = [score[n] for n in valid]
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
    eps = 0.2 * sd
    items = sorted([("best", score[best]), ("picker", score[pick]), ("random", score[rnd])],
                   key=lambda x: x[1])
    ranks = {}
    r = 0
    base = items[0][1]
    for idx, (name, s) in enumerate(items):
        if idx > 0 and s - base >= eps:
            r += 1
            base = s
        ranks[name] = r
    print("Score = distance to ideal over normalised goals (0 best, 1 worst).")
    print(f"Rows usable: {len(valid)}; tie tolerance {eps:.4f}")
    print(f"Picker (looked at {len(seen)} rows) chose row {pick}: score {score[pick]:.4f}")
    print(f"Random 12 best row {rnd}: score {score[rnd]:.4f}")
    print(f"True best row {best}: score {score[best]:.4f}")
    print("Ranks (0 best):", ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
