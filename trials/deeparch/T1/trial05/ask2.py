import sys, csv, json, math


def is_missing(v):
    return v is None or v.strip() == "?" or v.strip() == ""


def tofloat(v):
    try:
        return float(v)
    except Exception:
        return None


def load(path):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    return [h.strip() for h in r[0]], [x for x in r[1:] if x]


def build_features(header, rows, feat_idx):
    cols = []
    for j in feat_idx:
        vals = [row[j].strip() if j < len(row) else "?" for row in rows]
        present = [v for v in vals if not is_missing(v)]
        numeric = all(tofloat(v) is not None for v in present)
        if numeric:
            nums = [float(v) for v in present]
            mean = sum(nums) / len(nums) if nums else 0.0
            sd = math.sqrt(sum((x - mean) ** 2 for x in nums) / len(nums)) if nums else 1.0
            sd = sd or 1.0
            cols.append([((float(v) if not is_missing(v) else mean) - mean) / sd for v in vals])
        else:
            cats = sorted(set(present))
            for c in cats:
                cols.append([1.0 if v == c else 0.0 for v in vals])
    n = len(rows)
    return [[c[i] for c in cols] for i in range(n)]


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            M[i][i] = 1e-12
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            for c in range(i, n + 1):
                M[r][c] -= f * M[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def ridge_fit(X, y, lam=1.0):
    d = len(X[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for xi, yi in zip(X, y):
        v = xi + [1.0]
        for i in range(d):
            b[i] += v[i] * yi
            for j in range(d):
                A[i][j] += v[i] * v[j]
    for i in range(d - 1):
        A[i][i] += lam
    return solve(A, b)


def knn(X, y, q, k=5):
    ds = sorted((sum((a - b) ** 2 for a, b in zip(x, q)), yy) for x, yy in zip(X, y))[:k]
    w = [1.0 / (math.sqrt(d) + 1e-6) for d, _ in ds]
    return sum(wi * yy for wi, (_, yy) in zip(w, ds)) / sum(w)


def main():
    path = sys.argv[1]
    extra = set()
    for a in sys.argv[2:]:
        try:
            extra.add(int(a))
        except ValueError:
            pass
    header, rows = load(path)
    goals = [j for j, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [j for j, h in enumerate(header) if h.endswith("X")]
    feat = [j for j in range(len(header)) if j not in goals and j not in ignore]
    X = build_features(header, rows, feat)
    targets = [i for i, row in enumerate(rows)
               if i in extra or any(is_missing(row[g]) for g in goals)]
    guesses = {}
    for g in goals:
        tr = [i for i, row in enumerate(rows)
              if not is_missing(row[g]) and tofloat(row[g]) is not None]
        if not tr:
            continue
        Xt = [X[i] for i in tr]
        yt = [float(rows[i][g]) for i in tr]
        ym = sum(yt) / len(yt)
        try:
            w = ridge_fit(Xt, [v - ym for v in yt]) if len(tr) > 2 and Xt[0] else None
        except Exception:
            w = None
        for i in targets:
            pk = knn(Xt, yt, X[i], k=min(5, len(tr)))
            if w is not None:
                pr = ym + sum(a * b for a, b in zip(w, X[i] + [1.0]))
                p = 0.5 * pk + 0.5 * pr
            else:
                p = pk
            guesses.setdefault(str(i), {})[header[g]] = p
    for i, gd in guesses.items():
        for name, v in gd.items():
            print(f"Row {i}: estimated {name} = {v:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
