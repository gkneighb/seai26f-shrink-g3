import sys, json
from ezr import Tbl, csv, srand, the


def load(path):
    src = list(csv(path))
    header, data = src[0], src[1:]
    ys = [i for i, n in enumerate(header) if n.endswith(("+", "-")) and not n.endswith("X")]
    hidden = {}
    blind = []
    for i, r in enumerate(data):
        hidden[i] = [r[j] for j in ys]
        b = list(r)
        for j in ys:
            b[j] = "?"
        blind.append(b)
    return header, ys, hidden, blind


def scores(header, ys, hidden, labelled):
    k = len(ys)
    lo, hi = [], []
    for j in range(k):
        v = [hidden[i][j] for i in labelled
             if isinstance(hidden[i][j], (int, float))]
        lo.append(min(v) if v else 0)
        hi.append(max(v) if v else 1)
    out = {}
    for i in labelled:
        d, n = 0.0, 0
        for j in range(k):
            v = hidden[i][j]
            if not isinstance(v, (int, float)):
                continue
            x = (v - lo[j]) / (hi[j] - lo[j] + 1e-32)
            heaven = 0 if header[ys[j]].endswith("-") else 1
            d += abs(x - heaven) ** 2
            n += 1
        out[i] = (d / n) ** 0.5 if n else float("inf")
    return out


def choose(path, budget=12):
    header, ys, hidden, blind = load(path)
    t = Tbl([header] + blind)
    rows = t.rows
    n = len(rows)
    budget = min(budget, n)
    srand(the.seed)
    lab = []
    dist = {}

    def d(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in dist:
            dist[key] = t.distx(rows[a], rows[b])
        return dist[key]

    def farthest():
        best, bi = -1, None
        for i in range(n):
            if i in lab:
                continue
            m = min(d(i, j) for j in lab)
            if m > best:
                best, bi = m, i
        return bi

    lab.append(n // 2)
    while len(lab) < min(5, budget):
        lab.append(farthest())
    step = 0
    while len(lab) < budget:
        sc = scores(header, ys, hidden, lab)
        order = sorted(lab, key=lambda i: sc[i])
        if step % 3 == 2:
            nxt = farthest()
        else:
            tops = order[:2]
            best, nxt = float("inf"), None
            for i in range(n):
                if i in lab:
                    continue
                m = min(d(i, j) for j in tops)
                if m < best:
                    best, nxt = m, i
        lab.append(nxt)
        step += 1
    sc = scores(header, ys, hidden, lab)
    picks = sorted(lab, key=lambda i: sc[i])
    return lab, picks, sc, header, ys, hidden


def main(path, args):
    lab, picks, sc, header, ys, hidden = choose(path)
    print("Send these %d plans for full review (best first, by distance to heaven):" % len(picks))
    for i in picks:
        print(i, round(sc[i], 4), dict(zip([header[j] for j in ys], hidden[i])))
    print("RESULT " + json.dumps({"labelled": lab, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
