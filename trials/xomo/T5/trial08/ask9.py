import sys, json
from ezr import csv, Num


def load(file):
    rows = list(csv(file))
    return rows[0], rows[1:]


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def roles(names, data):
    xs, ys = [], []
    for at, s in enumerate(names):
        if not s[:1].isupper() or s.endswith("X"):
            continue
        if s == "DATA":
            continue
        col = [r[at] for r in data if at < len(r) and r[at] != "?"]
        if not col or not all(isnum(v) for v in col):
            continue
        (ys if s.endswith(("+", "-")) else xs).append(at)
    return xs, ys


def normer(data, at):
    n = Num("N", at)
    for r in data:
        if at < len(r) and r[at] != "?" and isnum(r[at]):
            n.add(r[at])
    return n


def scores(names, data, k=10):
    xs, ys = roles(names, data)
    nx = {a: normer(data, a) for a in xs}
    ny = {a: normer(data, a) for a in ys}
    X = [[nx[a].norm(r[a]) if a < len(r) and isnum(r[a]) else None for a in xs] for r in data]
    Y = [[ny[a].norm(r[a]) if a < len(r) and isnum(r[a]) else None for a in ys] for r in data]

    def dx(i, j):
        d, n = 0.0, 0
        for a, b in zip(X[i], X[j]):
            if a is None or b is None:
                continue
            d += abs(a - b); n += 1
        return d / n if n else 1.0

    out = []
    for i in range(len(data)):
        ds = sorted((dx(i, j), j) for j in range(len(data)) if j != i)[:k]
        tot, cnt = 0.0, 0
        for c in range(len(ys)):
            if Y[i][c] is None:
                continue
            vs = [Y[j][c] for _, j in ds if Y[j][c] is not None]
            if not vs:
                continue
            tot += abs(Y[i][c] - sum(vs) / len(vs)); cnt += 1
        out.append(tot / cnt if cnt else 0.0)
    return out


def main():
    names, data = load(sys.argv[1])
    sc = scores(names, data)
    order = sorted(range(len(data)), key=lambda i: -sc[i])
    print("Rows whose goals disagree most with similar plans (strangest first):")
    for i in order[:5]:
        print("row %d  strangeness %.3f" % (i, sc[i]))
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    for i in extra:
        if 0 <= i < len(data):
            print("requested row %d  strangeness %.3f" % (i, sc[i]))
    print("RESULT " + json.dumps({"strange": order[:5]}))


if __name__ == "__main__":
    main()
