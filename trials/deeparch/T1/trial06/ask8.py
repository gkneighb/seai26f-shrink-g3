import sys, csv, json, itertools


def num(s):
    try:
        v = float(s)
        return int(v) if v == int(v) and "." not in s and "e" not in s.lower() else v
    except Exception:
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for i in range(n):
            if i != c:
                f = M[i][c] / M[c][c]
                if f:
                    for j in range(c, n + 1):
                        M[i][j] -= f * M[c][j]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


class Model:
    def __init__(self, cols, X, y, lam=1.0):
        self.cols = cols
        self.stats = []
        for j in range(len(cols)):
            v = [x[j] for x in X]
            m = sum(v) / len(v)
            s = (sum((a - m) ** 2 for a in v) / len(v)) ** 0.5 or 1.0
            self.stats.append((m, s))
        F = [self.feat(x) for x in X]
        k = len(F[0])
        A = [[0.0] * k for _ in range(k)]
        b = [0.0] * k
        for f, t in zip(F, y):
            for i in range(k):
                b[i] += f[i] * t
                fi = f[i]
                for j in range(k):
                    A[i][j] += fi * f[j]
        for i in range(1, k):
            A[i][i] += lam
        A[0][0] += 1e-9
        self.w = solve(A, b)

    def feat(self, x):
        f = [1.0]
        for j, v in enumerate(x):
            m, s = self.stats[j]
            z = (v - m) / s
            f.append(z)
            f.append(z * z)
        return f

    def predict(self, x):
        return sum(a * b for a, b in zip(self.w, self.feat(x)))


def main():
    path = sys.argv[1]
    ridx = int(sys.argv[2])
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    inputs = [i for i, h in enumerate(header)
              if i != goal and not h.endswith("X")]
    data = []
    for r in rows:
        try:
            y = float(r[goal])
            x = [float(r[i]) for i in inputs]
        except Exception:
            data.append((r, None, None))
            continue
        data.append((r, x, y))
    ys = sorted(float(r[goal]) for r in rows if num(r[goal]) is not None)
    n = len(ys)
    med = ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2
    row = rows[ridx]
    cur = float(row[goal])
    print(f"Row {ridx}: bill {cur:.6g}; typical (median) bill {med:.6g}")
    if cur < med:
        print("This config is already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    train = [(x, y) for _, x, y in data if x is not None]
    model = Model(inputs, [t[0] for t in train], [t[1] for t in train])
    x0 = [float(row[i]) for i in inputs]
    base_pred = model.predict(x0)
    # candidate values per column
    cands = []
    rng = []
    for j in range(len(inputs)):
        vals = sorted(set(t[0][j] for t in train))
        rng.append((vals[-1] - vals[0]) or 1.0)
        if len(vals) > 15:
            vals = [vals[int(k * (len(vals) - 1) / 14)] for k in range(15)]
        cands.append([v for v in vals if v != x0[j]])
    nc = len(inputs)

    def cost(ch):
        return sum(abs(v - x0[j]) / rng[j] for j, v in ch.items())

    found = None
    for size in (1, 2):
        opts = []
        for combo in itertools.combinations(range(nc), size):
            for vs in itertools.product(*[cands[j] for j in combo]):
                x = x0[:]
                for j, v in zip(combo, vs):
                    x[j] = v
                p = model.predict(x)
                if p < med:
                    ch = dict(zip(combo, vs))
                    opts.append((cost(ch), ch, p))
        if opts:
            opts.sort(key=lambda o: o[0])
            found = opts[0]
            break
    if found is None:
        # greedy fallback
        ch = {}
        x = x0[:]
        for _ in range(nc):
            best = None
            for j in range(nc):
                for v in cands[j]:
                    t = x[:]
                    t[j] = v
                    p = model.predict(t)
                    if best is None or p < best[0]:
                        best = (p, j, v)
            if best is None or best[0] >= model.predict(x):
                break
            x[best[1]] = best[2]
            ch[best[1]] = best[2]
            if best[0] < med:
                break
        found = (cost(ch), ch, model.predict(x))
    _, ch, p = found
    out = {}
    for j, v in ch.items():
        out[header[inputs[j]]] = int(v) if v == int(v) else v
        print(f"Change {header[inputs[j]]}: {x0[j]:g} -> {v:g}")
    print(f"Model-predicted bill: {p:.6g} (baseline model estimate {base_pred:.6g}, typical {med:.6g})")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
