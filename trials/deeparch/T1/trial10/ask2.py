import sys, json, csv, math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def isnum(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def build_features(header, data, feat_idx):
    cols = []
    for j in feat_idx:
        vals = [r[j].strip() if j < len(r) else "?" for r in data]
        known = [v for v in vals if v != "?"]
        if known and all(isnum(v) for v in known):
            nums = [float(v) for v in known]
            m = sum(nums) / len(nums)
            sd = math.sqrt(sum((x - m) ** 2 for x in nums) / len(nums)) or 1.0
            cols.append([((float(v) if v != "?" else m) - m) / sd for v in vals])
        else:
            cats = sorted(set(known))
            for c in cats:
                cols.append([1.0 if v == c else 0.0 for v in vals])
    n = len(data)
    return [[c[i] for c in cols] for i in range(n)]


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            continue
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                for c in range(i, n + 1):
                    M[r][c] -= f * M[i][c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def ridge_fit(X, y, lam=1.0):
    d = len(X[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, t in zip(X, y):
        xv = x + [1.0]
        for i in range(d):
            b[i] += xv[i] * t
            for j in range(d):
                A[i][j] += xv[i] * xv[j]
    for i in range(d - 1):
        A[i][i] += lam
    return solve(A, b)


def predict(X, y, xq, k=5):
    ym = sum(y) / len(y)
    if len(X) < 3:
        return ym
    w = ridge_fit(X, y)
    xv = xq + [1.0]
    pr = sum(a * b for a, b in zip(w, xv))
    ds = sorted((math.dist(x, xq), t) for x, t in zip(X, y))[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in ds]
    pk = sum(wi * t for wi, (_, t) in zip(ws, ds)) / sum(ws)
    return 0.5 * pr + 0.5 * pk


def main():
    header, data = load(sys.argv[1])
    header = [h.strip() for h in header]
    goals = [j for j, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat = [j for j, h in enumerate(header)
            if j not in goals and not h.endswith("X")]
    X = build_features(header, data, feat)
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.isdigit() and int(a) < len(data)]
    else:
        targets = [i for i, r in enumerate(data)
                   if goals and all(j < len(r) and r[j].strip() == "?" for j in goals)]
    tset = set(targets)
    guesses = {}
    for i in targets:
        guesses[str(i)] = {}
    for g in goals:
        tr = [i for i, r in enumerate(data)
              if i not in tset and g < len(r) and r[g].strip() != "?" and isnum(r[g])]
        if not tr:
            continue
        TX = [X[i] for i in tr]
        Ty = [float(data[i][g]) for i in tr]
        for i in targets:
            guesses[str(i)][header[g]] = round(predict(TX, Ty, X[i]), 4)
    for i in targets:
        print("Row %d estimated bill: %s" % (i, guesses[str(i)]))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
